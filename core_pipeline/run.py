"""Windows-first image/video -> estimated SfM/MVS -> Poisson -> projected textures."""
import argparse, contextlib, importlib, importlib.util, json, os, shutil, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from core import *
from point_colors import refine_uniform_background

HERE=Path(__file__).resolve().parent
EXT={'.jpg','.jpeg','.png','.tif','.tiff','.bmp','.webp'}

def merge(a,b):
    result=dict(a)
    for k,v in b.items():result[k]=merge(result[k],v) if isinstance(v,dict) and isinstance(result.get(k),dict) else v
    return result

def config(path,args):
    path=Path(path).resolve();cfg=merge(load(HERE/'config.example.json'),load(path))
    if getattr(args,'images',None):cfg['input']['images']=str(Path(args.images).resolve());cfg['input']['video']=None
    if getattr(args,'video',None):cfg['input']['video']=str(Path(args.video).resolve());cfg['input']['images']=None
    if getattr(args,'output',None):cfg['output']=str(Path(args.output).resolve())
    if getattr(args,'masks',None):cfg['masks'].update(mode='provided',directory=str(Path(args.masks).resolve()))
    if getattr(args,'depth_backend',None):cfg['mvs']['backend']=args.depth_backend
    if getattr(args,'calibrated_workspace',None):
        cfg['calibrated']=merge(cfg['calibrated'] or {},{'workspace':str(Path(args.calibrated_workspace).resolve())})
    for key in ('masks','sources'):
        value=getattr(args,'calibrated_'+key,None)
        if value:
            require(cfg['calibrated'] is not None,'请提供 --calibrated-workspace。')
            cfg['calibrated'][key]=str(Path(value).resolve())
    for obj,keys in [(cfg,['output']),(cfg['input'],['images','video']),(cfg['masks'],['directory'])]:
        for k in keys:
            if obj.get(k):obj[k]=str((path.parent/obj[k]).resolve()) if not Path(obj[k]).is_absolute() else str(Path(obj[k]))
    for key,value in cfg['tools'].items():
        if value:
            cfg['tools'][key]=str(Path(shutil.which(value) or value).resolve()) if Path(value).is_absolute() or shutil.which(value) else str((path.parent/value).resolve())
    mvs=cfg['mvs']
    require(mvs['backend'] in ('colmap','mvsanywhere_hero'),'未知 MVS 深度后端。')
    if mvs['backend']=='mvsanywhere_hero':
        from hero import depth_range_settings
        require(not cfg['existing'],'Hero 需要照片/视频或已标定影像入口。')
        h=mvs['hero']
        depth_range_settings(h)
        for key in ('python','source_archive','checkpoint','hub','ffmpeg','dino_source_archive'):
            if h.get(key):h[key]=str((path.parent/h[key]).resolve())
        h['python_paths']=[str((path.parent/p).resolve()) for p in h['python_paths']]
        size=h['max_image_size']
        require(type(size) is int and size>=32 and size%16==0,'Hero 最长边必须是至少 32 的 16 倍数。')
    if cfg['calibrated'] is not None:
        require(mvs['backend']=='mvsanywhere_hero' and not cfg['existing'],'已标定影像入口需要 Hero。')
        for key in ('workspace','masks','sources'):
            if cfg['calibrated'].get(key):cfg['calibrated'][key]=str((path.parent/cfg['calibrated'][key]).resolve())
        require(all(cfg['calibrated'].get(k) for k in ('workspace','masks')),'已标定入口需要 workspace 和 masks。')
    if cfg['existing']:
        for key in ['pointcloud','cameras','images','masks','depth_dir']:
            if cfg['existing'].get(key):cfg['existing'][key]=str((path.parent/cfg['existing'][key]).resolve())
        require(cfg['existing'].get('same_coordinate_frame') is True and cfg['existing'].get('already_undistorted') is True,
            '已有点云入口必须明确声明 same_coordinate_frame=true 且 already_undistorted=true；不提供 GT/ICP 自动救援。')
    require(0<cfg['input']['max_image_size']<=8000 and cfg['input']['max_images']>=2,'输入尺寸或张数无效。')
    require(0<cfg['mvs']['min_mask_depth_views']<=65535 and cfg['resources']['cpu_threads']>=1,'资源/支持参数无效。')
    bg=cfg['masks']['uniform_background'];colors=cfg['point_colors']
    require(isinstance(bg['enabled'],bool) and isinstance(colors['enabled'],bool),'背景及颜色开关必须是布尔值。')
    require(isinstance(bg['border_pixels'],int) and bg['border_pixels']>=1 and 0<=bg['color_tolerance']<255 and 0<=bg['max_border_deviation']<=255,'背景参数无效。')
    require(isinstance(colors['min_views'],int) and colors['min_views']>=3 and 0<=colors['max_MAD']<=255 and 0<=colors['min_residual']<=255 and -1<=colors['normal_cos_min']<=1,'点云颜色参数无效。')
    require(isinstance(cfg['mvs']['mask_interior_pixels'],int) and cfg['mvs']['mask_interior_pixels']>=0,'掩码内侧像素参数无效。')
    return cfg

class Pipeline:
    def __init__(self,cfg):self.cfg=cfg;self.root=Path(cfg['output']);self.logs=self.root/'logs'
    def native(self,args,label,timeout=None):
        c=self.cfg;return command(args,self.logs/(label+'.log'),timeout or c['resources']['stage_timeout_seconds'],
            c['resources']['cpu_threads'],c['resources']['max_process_memory_gb'])
    def colmap_python(self,folder,operation,label,timeout=None,**params):
        job=folder/(label+'_colmap.json')
        save(job,dict(operation=operation,threads=self.cfg['resources']['cpu_threads'],**params))
        self.native([sys.executable,HERE/'colmap_python.py',job],label,timeout)

    def convert_cameras(self,model,text,label):
        text.mkdir()
        exe=self.cfg['tools']['colmap']
        if exe:
            self.native([exe,'model_converter','--input_path',model,'--output_path',text,'--output_type','TXT'],label)
        else:
            self.colmap_python(text,'convert',label,model=str(model),text=str(text))

    def depth_suffix(self):
        mvs=self.cfg['mvs']
        return 'geometric' if mvs['backend']=='mvsanywhere_hero' or mvs['geometric_consistency'] else 'photometric'
    def stage(self,name,fn,resume):
        target=self.root/name;marker=target/'stage_complete.json'
        if target.exists():
            require(resume and marker.is_file(),f'已存在未认证输出 {target}，请使用新的输出目录。')
            old=load(marker)
            require(all((target/p).is_file() and sha(target/p)==h for p,h in old['hashes'].items()),f'阶段输出已变化：{name}')
            print('复用已验证阶段',name,flush=True);return target
        temporary=self.root/(name+'.running')
        if temporary.exists():
            require(resume,'发现中断阶段；请显式使用 --resume 后重试。')
            failed=self.root/(name+'.failed_'+str(time.time_ns()))
            require(temporary.resolve().parent==self.root.resolve() and failed.resolve().parent==self.root.resolve(),'中断目录路径越界。')
            temporary.rename(failed)
        temporary.mkdir();print('开始',name,flush=True);start=time.monotonic()
        try:
            fn(temporary)
            files={p.relative_to(temporary).as_posix():sha(p) for p in temporary.rglob('*') if p.is_file()}
            require(bool(files),f'阶段无输出：{name}')
            save(temporary/'stage_complete.json',dict(seconds=time.monotonic()-start,hashes=files))
            temporary.rename(target)
        except Exception:
            save(temporary/'FAILED.json',dict(stage=name,error=traceback.format_exc()))
            raise
        return target

    def prepare(self,out):
        cfg=self.cfg;source=cfg['input'];folder=out/'images';folder.mkdir();records=[]
        def add(image,origin,seconds=None):
            image=ImageOps.exif_transpose(image).convert('RGB');native=image.size
            image.thumbnail((source['max_image_size'],source['max_image_size']),Image.Resampling.LANCZOS)
            name=f'frame_{len(records):05d}.png';image.save(folder/name)
            records.append(dict(name=name,source=origin,time_seconds=seconds,oriented_source_size=list(native),size=list(image.size)))
        if source.get('video'):
            import cv2
            cap=cv2.VideoCapture(source['video']);require(cap.isOpened(),'无法打开视频。')
            fps=cap.get(cv2.CAP_PROP_FPS);total=cap.get(cv2.CAP_PROP_FRAME_COUNT)
            require(fps>0,'视频帧率未知，请先转成常规 MP4 或提供照片。')
            step=max(1,round(fps/source['video_fps']),int(np.ceil(max(total-1,0)/max(source['max_images']-1,1))))
            index=0
            try:
                while len(records)<source['max_images']:
                    ok,frame=cap.read()
                    if not ok:break
                    if index%step==0:add(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),source['video'],index/fps)
                    index+=1
            finally:cap.release()
        else:
            require(bool(source.get('images')),'请选择 images 文件夹或 video 文件。')
            files=sorted(p for p in Path(source['images']).rglob('*') if p.is_file() and p.suffix.lower() in EXT)
            require(len(files)>=2,'照片少于两张。')
            chosen=np.unique(np.linspace(0,len(files)-1,min(len(files),source['max_images'])).round().astype(int))
            for i in chosen:
                with Image.open(files[i]) as image:add(image,str(files[i]))
        require(len(records)>=self.cfg['sfm']['min_registered_views'],'输入张数少于 min_registered_views。')
        if cfg['sfm']['single_camera']:require(len({tuple(r['size']) for r in records})==1,'single_camera=true 要求照片尺寸一致；请统一相机/画幅，或明确设为 false。')
        save(out/'frames.json',records)
        self.contact_sheet([folder/r['name'] for r in records],out/'input_contact_sheet.jpg')

    def masks(self,out):
        cfg=self.cfg;records=load(self.root/'01_prepare/frames.json');sfm=out/'sfm';warp=out/'warp_images';sfm.mkdir();warp.mkdir()
        mode=cfg['masks']['mode'];session=None
        if mode=='rembg':
            os.environ['REMBG_HOME']=str(HERE/'models');os.environ['U2NET_HOME']=str(HERE/'models')
            os.environ['OMP_NUM_THREADS']=str(cfg['resources']['cpu_threads'])
            from rembg import new_session
            session=new_session(cfg['masks']['model'],providers=['CPUExecutionProvider'])
        require(mode in ('rembg','provided','none'),'masks.mode 必须为 rembg/provided/none。')
        stats=[];previews=[]
        for row in records:
            with Image.open(self.root/'01_prepare/images'/row['name']) as image:
                if mode=='rembg':mask=session.predict(image)[0]
                elif mode=='provided':
                    require(bool(cfg['masks']['directory']),'provided 模式需要 masks.directory。')
                    original=Path(row['source']);candidates=[Path(cfg['masks']['directory'])/(row['name']+'.png'),Path(cfg['masks']['directory'])/row['name'],Path(cfg['masks']['directory'])/(original.name+'.png'),Path(cfg['masks']['directory'])/(original.stem+'.png')]
                    found=next((p for p in candidates if p.is_file()),None);require(found is not None,f'缺少原图掩码：{original.name}')
                    with Image.open(found) as source_mask:
                        mask=ImageOps.exif_transpose(source_mask).convert('L')
                        require(list(mask.size) in [row['oriented_source_size'],row['size']],'外部掩码必须与原图可见方向、尺寸一致。')
                        mask=mask.resize(image.size,Image.Resampling.NEAREST)
                else:mask=Image.new('L',image.size,255)
                a=np.array(mask.convert('L'))>=cfg['masks']['threshold']
                a,bg_report=refine_uniform_background(image,a,cfg['masks']['uniform_background']);fraction=float(a.mean())
                require(.005<fraction<=1,f'前景掩码异常：{row["name"]} ({fraction:.3f})')
                if mode!='none':require(fraction<.995,f'分割结果近乎全白：{row["name"]}')
                mask=Image.fromarray(a.astype(np.uint8)*255);mask.save(sfm/(row['name']+'.png'));mask.save(warp/row['name'])
                stats.append(dict(name=row['name'],foreground_fraction=fraction,background_refinement=bg_report))
                if len(stats)%5==0:print('前景掩码',len(stats),'/',len(records),flush=True)
                if len(previews)<20:
                    thumb=image.copy();overlay=Image.new('RGB',image.size,(225,225,225));overlay.paste(thumb,mask=mask);previews.append(overlay)
        save(out/'mask_report.json',dict(mode=mode,model=cfg['masks']['model'] if session else None,views=stats,not_geometry_ground_truth=True))
        self.contact_sheet(previews,out/'mask_contact_sheet.jpg')
        if session:save(out/'model_checksums.json',{str(p.relative_to(HERE)):sha(p) for p in (HERE/'models').rglob('*.onnx')})

    def sfm(self,out):
        cfg=self.cfg;exe=cfg['tools']['colmap'];db=out/'database.db';images=self.root/'01_prepare/images';sparse=out/'models';sparse.mkdir()
        if exe:
            gpu=colmap_option(exe,'feature_extractor',['FeatureExtraction.use_gpu','SiftExtraction.use_gpu'])
            size=colmap_option(exe,'feature_extractor',['FeatureExtraction.max_image_size','SiftExtraction.max_image_size'])
            threads=colmap_option(exe,'feature_extractor',['FeatureExtraction.num_threads','SiftExtraction.num_threads'])
            self.native([exe,'feature_extractor','--database_path',db,'--image_path',images,'--ImageReader.mask_path',self.root/'02_masks/sfm',
                '--ImageReader.camera_model',cfg['sfm']['camera_model'],'--ImageReader.single_camera',int(cfg['sfm']['single_camera']),
                gpu,int(cfg['sfm']['gpu']),size,cfg['input']['max_image_size'],threads,cfg['resources']['cpu_threads'],
                '--SiftExtraction.max_num_features',cfg['sfm']['max_features']],'features')
            mg=colmap_option(exe,'exhaustive_matcher',['FeatureMatching.use_gpu','SiftMatching.use_gpu'])
            mt=colmap_option(exe,'exhaustive_matcher',['FeatureMatching.num_threads','SiftMatching.num_threads'])
            self.native([exe,'exhaustive_matcher','--database_path',db,mg,int(cfg['sfm']['gpu']),mt,cfg['resources']['cpu_threads']],'matching')
            self.native([exe,'mapper','--database_path',db,'--image_path',images,'--output_path',sparse,
                '--Mapper.num_threads',cfg['resources']['cpu_threads']],'mapping')
        else:
            self.colmap_python(out,'sfm','sfm_pycolmap',database=str(db),images=str(images),model=str(sparse),
                masks=str(self.root/'02_masks/sfm'),settings=cfg['sfm'],max_image_size=cfg['input']['max_image_size'])
        candidates=[]
        for model in sorted(p for p in sparse.iterdir() if p.is_dir()):
            text=out/('txt_'+model.name)
            self.convert_cameras(model,text,'model_'+model.name)
            # Count every second non-comment image record; camera model can still contain distortion here.
            lines=[line for line in (text/'images.txt').read_text().splitlines() if not line.startswith('#')]
            candidates.append((len(lines)//2,model,text))
        require(bool(candidates),'SfM 没有生成模型；检查清晰度、视角重叠、人物运动和掩码。')
        count,model,text=max(candidates,key=lambda v:v[0]);total=len(load(self.root/'01_prepare/frames.json'))
        save(out/'registration_report.json',dict(input_views=total,registered_views=count,ratio=count/total,
            components=[dict(views=n,model=p.name) for n,p,_ in candidates],selected_component=model.name))
        require(count>=cfg['sfm']['min_registered_views'] and count/total>=cfg['sfm']['min_registered_ratio'],
            f'SfM 注册不足：{count}/{total}，已保存全部分量；不自动放宽阈值。')
        shutil.copytree(model,out/'selected_model')

    def dense(self,out):
        cfg=self.cfg;exe=cfg['tools']['colmap'];workspace=out/'workspace';mask_work=out/'mask_workspace'
        for target,image_path in [(workspace,self.root/'01_prepare/images'),(mask_work,self.root/'02_masks/warp_images')]:
            model=self.root/'03_sfm/selected_model'
            if exe:
                self.native([exe,'image_undistorter','--image_path',image_path,'--input_path',model,
                    '--output_path',target,'--output_type','COLMAP','--max_image_size',cfg['input']['max_image_size'],
                    '--num_patch_match_src_images',cfg['mvs']['source_images']], 'undistort_'+target.name)
            else:
                self.colmap_python(out,'undistort','undistort_'+target.name,images=str(image_path),model=str(model),
                    output=str(target),max_image_size=cfg['input']['max_image_size'],sources=cfg['mvs']['source_images'])
        cameras=out/'model_txt'
        self.convert_cameras(workspace/'sparse',cameras,'dense_cameras')
        cams=cameras_from_text(cameras);masks=out/'masks';masks.mkdir()
        require(sha(workspace/'sparse/cameras.bin')==sha(mask_work/'sparse/cameras.bin'),'RGB 与掩码去畸变的相机不一致。')
        refinements=[]
        for c in cams:
            with Image.open(mask_work/'images'/c['name']) as im:
                # Threshold after distortion warp to reject interpolated background pixels.
                a=np.array(im.convert('L'))>=200
            with Image.open(workspace/'images'/c['name']) as image:a,record=refine_uniform_background(image,a,cfg['masks']['uniform_background'])
            path=masks/(c['name']+'.png');path.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(a.astype(np.uint8)*255).save(path);refinements.append(dict(name=c['name'],**record))
        save(out/'background_refinement.json',refinements)
        validate_cameras(cams,workspace/'images',masks);save(out/'cameras.json',cams)
        self.stereo(out,workspace,masks,cams)

    def dense_calibrated(self,out):
        calibrated=self.cfg['calibrated'];source=Path(calibrated['workspace']);mask_source=Path(calibrated['masks'])
        workspace=out/'workspace';workspace.mkdir()
        shutil.copytree(source/'sparse',workspace/'sparse',ignore=shutil.ignore_patterns('*.txt'))
        self.convert_cameras(workspace/'sparse',out/'model_txt','calibrated_cameras')
        cams=cameras_from_text(out/'model_txt');validate_cameras(cams,source/'images',mask_source)
        masks=out/'masks';masks.mkdir();refinements=[]
        for c in cams:
            name=c['name'];rgb=workspace/'images'/name;rgb.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/'images'/name,rgb)
            with Image.open(mask_source/(name+'.png')) as mask, Image.open(rgb) as image:
                a,record=refine_uniform_background(image,np.asarray(mask.convert('L'))>127,self.cfg['masks']['uniform_background'])
            dest=masks/(name+'.png');dest.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(a.astype(np.uint8)*255).save(dest);refinements.append(dict(name=name,**record))
        save(out/'background_refinement.json',refinements);save(out/'cameras.json',cams)
        self.stereo(out,workspace,masks,cams,load(calibrated['sources']) if calibrated.get('sources') else None)

    def stereo(self,out,workspace,masks,cams,fixed_sources=None):
        cfg=self.cfg;exe=cfg['tools']['colmap'];mvs=cfg['mvs']
        gpu_inventory=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,name,memory.total,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=15,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        selector=mvs['hero']['gpu'] if mvs['backend']=='mvsanywhere_hero' else mvs['gpu_index']
        save(out/'gpu_before.json',dict(returncode=gpu_inventory.returncode,inventory=gpu_inventory.stdout,requested_index=selector))
        require(gpu_inventory.returncode==0,'MVS 需要可用的 NVIDIA CUDA GPU。')
        if mvs['backend']=='mvsanywhere_hero':
            settings=mvs['hero'];job=out/'hero_job.json'
            arguments=dict(workspace=str(workspace),masks=str(masks),results=str(out/'hero_raw'),settings=settings,
                threads=cfg['resources']['cpu_threads'],cameras=cams,fixed_sources=fixed_sources)
            save(job,arguments)
            self.native([settings['python'] or sys.executable,HERE/'hero.py',job],'hero_depth')
            arguments.update(workspace='workspace',masks='masks',results='hero_raw');save(job,arguments)
        else:
            self.native([exe,'patch_match_stereo','--workspace_path',workspace,'--workspace_format','COLMAP',
                '--PatchMatchStereo.max_image_size',mvs['max_image_size'],'--PatchMatchStereo.gpu_index',mvs['gpu_index'],
                '--PatchMatchStereo.geom_consistency',int(mvs['geometric_consistency']),'--PatchMatchStereo.filter','1',
                '--PatchMatchStereo.cache_size',mvs['cache_gb']],'patch_match')
        suffix=self.depth_suffix();fused=out/'fused_raw.ply'
        if exe:
            args=[exe,'stereo_fusion','--workspace_path',workspace,'--workspace_format','COLMAP','--input_type',suffix,
                '--output_path',fused,'--StereoFusion.num_threads',cfg['resources']['cpu_threads'],
                '--StereoFusion.min_num_pixels',mvs['min_fusion_pixels'],'--StereoFusion.cache_size',mvs['cache_gb']]
            try:args.extend([colmap_option(exe,'stereo_fusion',['StereoFusion.mask_path']),masks])
            except RuntimeError:pass  # Foreground/depth filtering below is still mandatory.
            self.native(args,'fusion')
        else:
            self.colmap_python(out,'fusion','fusion',workspace=str(workspace),output=str(fused),suffix=suffix,masks=str(masks),
                min_pixels=mvs['min_fusion_pixels'],cache_gb=mvs['cache_gb'])
        self.filter_colors(out,out/'fused_raw.ply',cams,workspace/'images',masks,workspace/'stereo/depth_maps',cfg['mvs']['min_points'])

    def filter_colors(self,out,pointcloud,cams,images,masks,depth,min_points):
        cfg=self.cfg
        job=dict(pointcloud=str(pointcloud),cameras=cams,images=str(images),masks=str(masks),depth_dir=str(depth) if depth else None,
            depth_suffix=self.depth_suffix(),output=str(out),
            mask_interior_pixels=cfg['mvs']['mask_interior_pixels'],depth_relative_tolerance=cfg['mvs']['depth_relative_tolerance'],
            min_different_views=cfg['mvs']['min_mask_depth_views'],min_points=min_points,point_colors=cfg['point_colors'])
        save(out/'point_color_job.json',job)
        self.native([sys.executable,HERE/'point_colors.py',out/'point_color_job.json'],'point_filter_colors')
        job['output']='.';save(out/'point_color_job.json',job)

    def prepare_existing(self,out):
        e=self.cfg['existing'];cams=load(e['cameras']);masks=out/'masks';masks.mkdir();records=[]
        for c in cams:
            with Image.open(Path(e['masks'])/(c['name']+'.png')) as image:a=np.array(image.convert('L'))>127
            with Image.open(Path(e['images'])/c['name']) as image:a,record=refine_uniform_background(image,a,self.cfg['masks']['uniform_background'])
            path=masks/(c['name']+'.png');path.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(a.astype(np.uint8)*255).save(path);records.append(dict(name=c['name'],**record))
        save(out/'background_refinement.json',records);save(out/'cameras.json',cams)
        self.filter_colors(out,e['pointcloud'],cams,e['images'],masks,e.get('depth_dir'),100)

    def mesh(self,out):
        cfg=self.cfg;source=self.root/('04_existing' if cfg['existing'] else '04_dense')/'points.ply'
        p,n,rgb=read_points(source);require(len(p)>=100,'泊松输入少于100点。')
        before=sha(source)
        if cfg['tools']['poisson']:
            self.native([cfg['tools']['poisson'],'--in',source,'--out',out/'poisson_raw.ply','--depth',cfg['poisson']['depth'],
                '--threads',cfg['resources']['cpu_threads'],'--maxMemory',cfg['poisson']['max_memory_gb'],'--density','--verbose'],
                'poisson',cfg['resources']['poisson_timeout_seconds'])
        else:
            self.colmap_python(out,'poisson','poisson',cfg['resources']['poisson_timeout_seconds'],
                input=str(source),output=str(out/'poisson_raw.ply'),depth=cfg['poisson']['depth'])
        v,f=read_mesh(out/'poisson_raw.ply');require(sha(source)==before,'源点云发生变化。')
        from scipy.spatial import cKDTree
        tree=cKDTree(p);distance=tree.query(v,workers=cfg['resources']['cpu_threads'])[0]
        save(out/'mesh_report.json',dict(input_points=len(p),vertices=len(v),triangles=len(f),source_sha256=before,
            vertex_to_source_point_distance_quantiles=np.quantile(distance,[.5,.95,.99,1]).tolist(),
            distance_is_not_independent_accuracy=True,units='arbitrary SfM units',GT_used=False))

    def texture(self,out):
        cfg=self.cfg
        if cfg['existing']:
            e=cfg['existing'];cams=load(self.root/'04_existing/cameras.json');images=e['images'];masks=str(self.root/'04_existing/masks');depth=e.get('depth_dir')
        else:
            d=self.root/'04_dense';cams=load(d/'cameras.json');images=str(d/'workspace/images');masks=str(d/'masks');depth=str(d/'workspace/stereo/depth_maps')
        validate_cameras(cams,images,masks)
        job=dict(mesh=str(self.root/'05_mesh/poisson_raw.ply'),output=str(out),images=images,masks=masks,depth_dir=depth,
            pointcloud=str(self.root/('04_existing' if cfg['existing'] else '04_dense')/'points.ply'),
            depth_suffix=self.depth_suffix(),cameras=cams,
            texture=cfg['texture'],blender=cfg['tools']['blender'],resources=cfg['resources'])
        save(out/'job.json',job)
        self.native([sys.executable,HERE/'texture.py',out/'job.json'],'texture')
        # Runtime job contained a staging path; preserve a relocatable receipt instead.
        job['output']='.';save(out/'job.json',job)

    def package(self,out):
        t=self.root/'06_texture';shutil.copytree(t/'model',out/'model')
        for name in ['texture_report.json','validation.json','geometry_report.json']:
            if (t/name).is_file():shutil.copyfile(t/name,out/name)
        evidence=self.root/('04_existing' if self.cfg['existing'] else '04_dense')
        for name in ['color_report.json','point_support.npz','point_color_provenance.npz','background_refinement.json']:
            if (evidence/name).is_file():shutil.copyfile(evidence/name,out/name)
        if (evidence/'hero_raw/report.json').is_file():shutil.copyfile(evidence/'hero_raw/report.json',out/'hero_report.json')
        (out/'README.txt').write_text('解压后打开 model/model.obj，保留 model.mtl 和 textures 文件夹。\n模型使用估计 SfM 坐标，未标定物理毫米；贴图覆盖率不等于几何精度。\nface_provenance.npz: 0=灰色未知；1=缓存深度通过；2=深度缺失时的网格可见性回退。\n泊松推断表面与回退贴图不等于新增观测。未认证可打印性。\n',encoding='utf-8')
        save(out/'manifest.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()})
        with zipfile.ZipFile(out/'model_bundle.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in out.rglob('*'):
                if p.is_file() and p.name!='model_bundle.zip':z.write(p,p.relative_to(out).as_posix())
        with zipfile.ZipFile(out/'model_bundle.zip') as z:require(z.testzip() is None,'ZIP CRC 校验失败。')

    @staticmethod
    def contact_sheet(images,path):
        n=min(20,len(images));canvas=Image.new('RGB',(5*240,((n+4)//5)*180),'white')
        for i,item in enumerate(images[:n]):
            if isinstance(item,Path):
                with Image.open(item) as im:thumb=im.convert('RGB')
            else:thumb=item.copy()
            thumb.thumbnail((236,176));canvas.paste(thumb,((i%5)*240,(i//5)*180))
        canvas.save(path)

    def run(self,resume=False,until=None):
        cfg=self.cfg;source_files=[]
        if not cfg['existing'] and not cfg['calibrated'] and cfg['input'].get('images'):
            require(not self.root.resolve().is_relative_to(Path(cfg['input']['images']).resolve()),'输出目录不能放在输入照片文件夹内部。')
        if cfg['existing']:
            e=cfg['existing'];source_files=[Path(e['pointcloud']),Path(e['cameras'])]
            cams=load(e['cameras']);validate_cameras(cams,e['images'],e['masks'])
            for c in cams:
                source_files.extend([Path(e['images'])/c['name'],Path(e['masks'])/(c['name']+'.png')])
                if e.get('depth_dir'):
                    suffix='geometric' if cfg['mvs']['geometric_consistency'] else 'photometric'
                    path=Path(e['depth_dir'])/(c['name']+'.'+suffix+'.bin')
                    if path.is_file():source_files.append(path)
        elif cfg['calibrated']:
            calibration=cfg['calibrated'];workspace=Path(calibration['workspace']);masks=Path(calibration['masks'])
            require(all((workspace/'sparse'/name).is_file() for name in ('cameras.bin','images.bin','points3D.bin'))
                and (workspace/'images').is_dir() and masks.is_dir(),'已标定输入需要 COLMAP 去畸变 images、sparse 二进制及前景 masks。')
            for folder in (workspace,masks):
                require(not self.root.resolve().is_relative_to(folder.resolve()),'输出目录不能放入已标定输入目录。')
            source_files=sorted((workspace/'sparse').glob('*.bin'))
            source_files += sorted(p for p in (workspace/'images').rglob('*') if p.suffix.lower() in EXT and p.is_file())
            source_files += sorted(masks.rglob('*.png'))
            if calibration.get('sources'):source_files.append(Path(calibration['sources']))
        elif cfg['input'].get('video'):source_files=[Path(cfg['input']['video'])]
        else:
            require(bool(cfg['input'].get('images')),'需要输入图像文件夹或视频。')
            source_files=sorted(p for p in Path(cfg['input']['images']).rglob('*') if p.is_file() and p.suffix.lower() in EXT)
        if cfg['masks']['mode']=='provided' and not cfg['existing'] and not cfg['calibrated']:
            require(cfg['masks']['directory'],'provided 模式需要 masks.directory。')
            source_files+=sorted(Path(cfg['masks']['directory']).rglob('*.png'))
        require(bool(source_files),'未找到输入文件。')
        for p in source_files:require(not p.resolve().is_relative_to(self.root.resolve()),'输出目录不能包含输入或与输入重叠。')
        fingerprints={str(p.resolve()):sha(p) for p in source_files}
        marker=self.root/'run_config.json'
        code=['run.py','core.py','texture.py','visibility.py','preview.py','point_colors.py']
        if cfg['mvs']['backend']=='mvsanywhere_hero':code+=['hero.py','colmap_python.py']
        identity=dict(config=cfg,inputs=fingerprints,code_hashes={name:sha(HERE/name) for name in code},
            tool_hashes={k:sha(v) for k,v in cfg['tools'].items() if v and Path(v).is_file()})
        if marker.exists():require(resume and load(marker)==identity,'配置、源码、工具或源文件已变化；请使用新的输出目录。')
        else:
            require(not self.root.exists() or not any(self.root.iterdir()),'输出目录非空；请指定一个新目录。')
            self.root.mkdir(parents=True,exist_ok=True);save(marker,identity)
        stages=[('01_prepare',self.prepare),('02_masks',self.masks),('03_sfm',self.sfm),('04_dense',self.dense),('05_mesh',self.mesh),('06_texture',self.texture),('07_delivery',self.package)]
        if cfg['existing']:
            require(until in (None,'mesh','texture','delivery'),'已有点云模式只能停止在 mesh/texture/delivery。')
            stages=[('04_existing',self.prepare_existing)]+stages[4:]
        if cfg['calibrated']:
            stages=[('04_dense',self.dense_calibrated)]+stages[4:]
        try:
            for name,fn in stages:
                self.stage(name,fn,resume)
                if until and name.split('_',1)[1]==until:break
            require(all(sha(p)==h for p,h in fingerprints.items()),'处理期间源文件发生变化。')
            save(self.root/'run_status.json',dict(status='complete' if not until or until=='delivery' else 'stopped_at_requested_stage',
                last_stage=name,source_files_unchanged=True,GT_mesh_or_alignment_loaded_by_pipeline=False,
                camera_source='user_supplied_calibration_provenance_not_audited' if cfg['existing'] or cfg['calibrated'] else 'estimated_from_input_RGB_by_SfM',
                depth_backend=cfg['mvs']['backend'] if not cfg['existing'] else None,
                GT_camera_file_used_for_photo_reconstruction=None if cfg['existing'] or cfg['calibrated'] else False,printing_certified=False))
            print('完成：',self.root/name,flush=True)
        except Exception:
            save(self.root/'run_status.json',dict(status='failed',error=traceback.format_exc(),automatic_retry=False));raise

STAGES=('prepare','masks','sfm','dense','mesh','texture','delivery')


def required_tools(cfg,until):
    last=STAGES.index(until or 'delivery')
    if cfg['calibrated']:
        require(last>=STAGES.index('dense'),'已标定影像入口只能停止在 dense 或后续阶段。')
    if cfg['existing']:
        require(last>=STAGES.index('mesh'),'已有点云入口只能停止在 mesh 或后续阶段。')
    tools=[]
    hero=cfg['mvs']['backend']=='mvsanywhere_hero'
    # PyCOLMAP also provides Poisson meshing when the native binary is absent.
    pycolmap_available=importlib.util.find_spec('pycolmap') is not None
    if last>=STAGES.index('sfm') and not cfg['existing']:
        if cfg['tools']['colmap'] or not pycolmap_available:tools.append('colmap')
    if last>=STAGES.index('mesh') and (cfg['tools']['poisson'] or not pycolmap_available):tools.append('poisson')
    if last>=STAGES.index('texture') and (not hero or cfg['tools']['blender'] or cfg['texture']['visibility_fallback']):
        tools.append('blender')
    return tools


def doctor(cfg,until=None):
    report={}
    for module in ['numpy','scipy','PIL','plyfile','psutil','cv2','rembg','onnxruntime']:
        try:importlib.import_module(module);report[module]=True
        except Exception as error:report[module]=False;report[module+'_error']=str(error)
    for tool,path in cfg['tools'].items():report[tool]=dict(path=path,exists=bool(path and Path(path).is_file()))
    report['no_models_downloaded_by_doctor']=True
    required=['numpy','scipy','PIL','plyfile','psutil','cv2']
    if cfg['masks']['mode']=='rembg' and not cfg['existing'] and not cfg['calibrated']:required+=['rembg','onnxruntime']
    if cfg['mvs']['backend']=='mvsanywhere_hero':
        from hero import check_assets
        try:check_assets(cfg['mvs']['hero']);report['hero_assets']=True
        except RuntimeError as error:report['hero_assets']=False;report['hero_error']=str(error)
        report['pycolmap']=importlib.util.find_spec('pycolmap') is not None
        required+=['hero_assets']
    tools=required_tools(cfg,until)
    print(json.dumps(report,ensure_ascii=False,indent=2));return all(report[k]['exists'] for k in tools) and all(report[k] for k in required)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['doctor','run']);p.add_argument('--config',default=str(HERE/'config.windows.json'))
    g=p.add_mutually_exclusive_group();g.add_argument('--images');g.add_argument('--video');g.add_argument('--calibrated-workspace')
    p.add_argument('--calibrated-masks');p.add_argument('--calibrated-sources');p.add_argument('--masks')
    p.add_argument('--depth-backend',choices=['colmap','mvsanywhere_hero'])
    p.add_argument('--output');p.add_argument('--resume',action='store_true');p.add_argument('--until',choices=STAGES)
    args=p.parse_args();cfg=config(args.config,args)
    if args.command=='doctor':sys.exit(0 if doctor(cfg,args.until) else 2)
    for name in required_tools(cfg,args.until):
        path=cfg['tools'][name];require(path and Path(path).is_file(),f'缺少工具 {name}：{path}')
    if cfg['mvs']['backend']=='mvsanywhere_hero' and STAGES.index(args.until or 'delivery')>=STAGES.index('dense'):
        from hero import check_assets
        check_assets(cfg['mvs']['hero'])
    Pipeline(cfg).run(args.resume,args.until)

if __name__=='__main__':main()
