"""Small reproducible software checks; analytic sphere fixtures are NOT human-quality evidence."""
import argparse,json,tempfile,unittest,sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,map_coordinates
from core import *
from run import Pipeline,merge,HERE,config as load_config
from point_colors import refine_uniform_background,process as point_process

def fixture(root,views=8,size=160):
    root=Path(root);images=root/'images';masks=root/'masks';depth=root/'depth'
    for p in [images,masks,depth]:p.mkdir(parents=True)
    rng=np.random.default_rng(24);texture=rng.random((256,512,3))
    texture=.3*gaussian_filter(texture,[.6,.6,0])+.7*gaussian_filter(texture,[2.5,2.5,0]);texture=(texture-texture.min())/np.ptp(texture)
    yy,xx=np.mgrid[:size,:size];pixels=np.stack([xx+.5,yy+.5,np.ones((size,size))],axis=-1)
    focal=size*1.15;k=np.array([[focal,0,size/2],[0,focal,size/2],[0,0,1.]])
    cameras=[]
    for j in range(views):
        angle=j*2*np.pi/views;camera=np.array([3*np.cos(angle),3*np.sin(angle),.25])
        forward=-camera/np.linalg.norm(camera);right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(forward,right)
        r=np.array([right,down,forward]);t=-r@camera
        rays=pixels@np.linalg.inv(k).T@r;b=(rays*camera).sum(2);a=(rays*rays).sum(2);discriminant=b*b-a*((camera*camera).sum()-1)
        mask=discriminant>0;distance=(-b-np.sqrt(np.maximum(discriminant,0)))/a
        xyz=camera+rays*distance[:,:,None];longitude=(np.arctan2(xyz[:,:,1],xyz[:,:,0])/(2*np.pi)+.5)*511;latitude=(np.arccos(np.clip(xyz[:,:,2],-1,1))/np.pi)*255
        rgb=np.stack([map_coordinates(texture[:,:,c],[latitude,longitude],order=1,mode='wrap') for c in range(3)],axis=-1)
        rgb=np.where(mask[:,:,None],rgb,.92);name=f'sphere_{j:03d}.png'
        Image.fromarray(np.clip(rgb*255,0,255).astype(np.uint8)).save(images/name)
        Image.fromarray(mask.astype(np.uint8)*255).save(masks/(name+'.png'))
        # Full-resolution COLMAP depth, with one intentional hole to exercise fallback.
        z=np.where(mask,distance,0).astype('<f4')
        if j==0:z[:,size//2-15:size//2+15]=0
        (depth/(name+'.geometric.bin')).write_bytes(f'{size}&{size}&1&'.encode()+z.tobytes())
        cameras.append(dict(name=name,WH=[size,size],K=k.tolist(),cam_from_world=np.c_[r,t].tolist(),image_id=j+1))
    save(root/'cameras.json',cameras)
    i=np.arange(4000);z=1-2*(i+.5)/len(i);theta=i*np.pi*(3-np.sqrt(5));p=np.c_[np.sqrt(1-z*z)*np.cos(theta),np.sqrt(1-z*z)*np.sin(theta),z].astype(np.float32)
    write_points(root/'points.ply',p,p,np.full(p.shape,150,np.uint8));return root

class Checks(unittest.TestCase):
    def test_hero_silhouette_bounds_cover_visible_surface_and_reject_repeated_pose(self):
        from hero_depth_range import silhouette_hull_depth_ranges

        with tempfile.TemporaryDirectory() as directory:
            root = fixture(directory)
            cameras = load(root/'cameras.json')
            ranges = silhouette_hull_depth_ranges(cameras, root/'masks')
            self.assertEqual(set(ranges), {camera['name'] for camera in cameras})
            for name, (near, far) in ranges.items():
                depth = depth_map(root/'depth'/(name+'.geometric.bin'))
                foreground = depth[depth > 0]
                self.assertTrue(np.all((near <= foreground) & (foreground <= far)))
            repeated = [dict(camera, cam_from_world=cameras[0]['cam_from_world']) for camera in cameras]
            self.assertEqual(silhouette_hull_depth_ranges(repeated, root/'masks'), {})

    def test_hero_camera_grid_fixed_sources_and_depth_layout(self):
        from hero import image_size, select_sources, write_map

        cameras=[dict(name=f'{i}.png',WH=[1999,1124]) for i in range(5)]
        self.assertEqual(image_size(cameras,768),(768,432))
        names=[c['name'] for c in cameras]
        sources={name:[other for other in names if other!=name] for name in names}
        self.assertEqual(select_sources(cameras,{},sources),sources)
        with self.assertRaises(RuntimeError):
            select_sources(cameras,{},dict(sources,**{names[0]:[names[0],*names[2:]]}))
        with tempfile.TemporaryDirectory() as directory:
            depth=np.arange(6,dtype=np.float32).reshape(2,3)
            path=Path(directory)/'depth.bin';write_map(path,depth)
            np.testing.assert_array_equal(depth_map(path),depth)
            normal=Path(directory)/'normal.bin';write_map(normal,np.stack([depth,depth+10,depth+20],axis=-1))
            expected=np.array([depth,depth+10,depth+20],dtype='<f4')
            self.assertEqual(normal.read_bytes(),b'3&2&3&'+expected.tobytes())

    def test_background_refinement_opt_in_and_uniformity_guard(self):
        opt=dict(enabled=False,border_pixels=4,color_tolerance=12,max_border_deviation=3)
        a=np.full((64,64,3),231,np.uint8);a[20:44,20:44]=30;mask=np.ones((64,64),bool)
        np.testing.assert_array_equal(refine_uniform_background(Image.fromarray(a),mask,opt)[0],mask)
        opt['enabled']=True;refined,report=refine_uniform_background(Image.fromarray(a),mask,opt)
        self.assertTrue(refined[30,30]);self.assertFalse(refined[0,0]);self.assertEqual(refined.sum(),24*24)
        a[:8,:32]=0
        with self.assertRaises(RuntimeError):refine_uniform_background(Image.fromarray(a),mask,opt)

    def test_multiview_RGB_consensus_preserves_white_clothing_and_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ['images','masks','depth','out','out_two']:(root/name).mkdir()
            x,y=np.meshgrid(np.linspace(-.4,.4,10),np.linspace(-.4,.4,10));p=np.c_[x.ravel(),y.ravel(),np.zeros(100)].astype(np.float32)
            n=np.tile([0,0,1],(100,1)).astype(np.float32);original=np.full((100,3),235,np.uint8)
            write_points(root/'source.ply',p,n,original);cams=[]
            for j in range(4):
                name=f'{j}.png';image=np.full((64,64,3),235,np.uint8)
                if j<3:image[:,:32]=[30,45,60]  # One contaminated view must not outvote three valid views.
                Image.fromarray(image).save(root/'images'/name);Image.fromarray(np.full((64,64),255,np.uint8)).save(root/'masks'/(name+'.png'))
                (root/'depth'/(name+'.geometric.bin')).write_bytes(b'64&64&1&'+np.full((64,64),2,dtype='<f4').tobytes())
                cams.append(dict(name=name,WH=[64,64],K=[[30,0,32],[0,30,32],[0,0,1]],cam_from_world=[[1,0,0,0],[0,-1,0,0],[0,0,-1,2]]))
            job=dict(pointcloud=str(root/'source.ply'),cameras=cams,images=str(root/'images'),masks=str(root/'masks'),depth_dir=str(root/'depth'),
                depth_suffix='geometric',output=str(root/'out'),mask_interior_pixels=3,depth_relative_tolerance=.01,min_different_views=3,min_points=1,
                point_colors=dict(enabled=True,min_views=3,normal_cos_min=.1,max_MAD=20,min_residual=30))
            point_process(job);pp,nn,cc=read_points(root/'out/points.ply')
            np.testing.assert_array_equal(pp,p);np.testing.assert_array_equal(nn,n)
            np.testing.assert_array_equal(cc[p[:,0]<0],np.tile([30,45,60],(50,1)))
            np.testing.assert_array_equal(cc[p[:,0]>0],original[p[:,0]>0])
            job.update(cameras=cams[:2],output=str(root/'out_two'),min_different_views=2)
            point_process(job);np.testing.assert_array_equal(read_points(root/'out_two/points.ply')[2],original)

    def test_existing_cloud_without_depth_preserves_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            r=Path(directory);(r/'out').mkdir();p=np.ones((100,3),np.float32);n=p.copy();write_points(r/'in.ply',p,n,np.full((100,3),235,np.uint8))
            point_process(dict(pointcloud=str(r/'in.ply'),cameras=[],point_colors=dict(enabled=True),output=str(r/'out'),depth_dir=None))
            self.assertEqual(sha(r/'in.ply'),sha(r/'out/points.ply'))

    def test_logs_are_preserved_on_explicit_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            log=Path(directory)/'step.log'
            command([sys.executable,'-c','print("first")'],log,10)
            command([sys.executable,'-c','print("second")'],log,10)
            self.assertIn('second',log.read_text());old=list((log.parent/'archive').glob('*.log'))
            self.assertEqual(len(old),1);self.assertIn('first',old[0].read_text())
    def test_depth_format_and_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'d.bin';a=np.arange(12,dtype='<f4').reshape(3,4);p.write_bytes(b'4&3&1&'+a.tobytes())
            np.testing.assert_array_equal(depth_map(p),a);p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(RuntimeError):depth_map(p)
    def test_camera_spaces_and_distortion_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);(p/'cameras.txt').write_text('1 PINHOLE 100 100 90 90 50 50\n')
            (p/'images.txt').write_text('# header\n1 1 0 0 0 0 0 3 1 image with spaces.png\n\n')
            cameras=cameras_from_text(p);self.assertEqual(cameras[0]['name'],'image with spaces.png')
            uv,z=project(np.array([[0,0,0.]]),cameras[0]);np.testing.assert_allclose(uv,[[50,50]]);np.testing.assert_allclose(z,[3])
            (p/'cameras.txt').write_text('1 SIMPLE_RADIAL 100 100 90 50 50 .1\n')
            with self.assertRaises(RuntimeError):cameras_from_text(p)
    def test_resized_depth_sampling(self):
        c=dict(WH=[200,100]);d=np.arange(50*100).reshape(50,100)
        got,inside=sample_depth(np.array([[0,0],[198,98],[-1,1]]),c,d)
        np.testing.assert_array_equal(got[:2],[0,4999]);self.assertFalse(inside[2])
    def test_resume_rejects_changed_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg=load(HERE/'config.example.json');cfg['output']=directory;p=Pipeline(cfg)
            p.stage('dummy',lambda out:(out/'a.txt').write_text('original'),False)
            p.stage('dummy',lambda out:None,True);(Path(directory)/'dummy/a.txt').write_text('changed')
            with self.assertRaises(RuntimeError):p.stage('dummy',lambda out:None,True)
    def test_video_sampling_is_bounded(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);video=root/'clip.avi';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(80,60))
            self.assertTrue(writer.isOpened())
            for j in range(30):writer.write(np.full((60,80,3),j*5,np.uint8))
            writer.release();cfg=load(HERE/'config.example.json');cfg['input'].update(video=str(video),images=None,max_images=5,video_fps=3,max_image_size=64);cfg['sfm']['min_registered_views']=2
            p=Pipeline(cfg);out=root/'prepare';out.mkdir();p.prepare(out);rows=load(out/'frames.json')
            self.assertLessEqual(len(rows),5);self.assertGreaterEqual(len(rows),3);self.assertTrue(all(max(r['size'])<=64 for r in rows))

def native_smoke(root,mode):
    """Native smoke is opt-in: no GT mesh/camera supplied to the SfM photo mode."""
    root=Path(root).resolve();require(not root.exists(),'请给测试提供一个新目录。')
    source=fixture(root/'fixture',20 if mode=='photos' else 8,384 if mode=='photos' else 160)
    cfg=load_config(HERE/'config.windows.json',argparse.Namespace(images=None,video=None,output=None));cfg['output']=str(root/'result')
    cfg['poisson']['depth']=6;cfg['resources'].update(stage_timeout_seconds=300,poisson_timeout_seconds=120)
    cfg['texture'].update(max_size=384,depth_relative_tolerance=.03,seam_smoothing_rounds=1)
    if mode=='existing':
        cfg['existing']=dict(pointcloud=str(source/'points.ply'),cameras=str(source/'cameras.json'),images=str(source/'images'),masks=str(source/'masks'),depth_dir=str(source/'depth'),same_coordinate_frame=True,already_undistorted=True)
    else:
        cfg['input'].update(images=str(source/'images'),video=None,max_images=20,max_image_size=384)
        cfg['masks'].update(mode='provided',directory=str(source/'masks'))
        cfg['sfm'].update(gpu=False,camera_model='SIMPLE_RADIAL',min_registered_views=8,min_registered_ratio=.6,max_features=4096)
        cfg['mvs'].update(max_image_size=128,source_images=4,min_points=100,min_mask_depth_views=2,depth_relative_tolerance=.03)
    save(root/'smoke_config.json',cfg);Pipeline(cfg).run()
    result=load(root/'result/06_texture/texture_report.json');require(result['colored_face_fraction']>.5,'合成贴图覆盖异常。')
    save(root/'smoke_result.json',dict(passed=True,mode=mode,texture_report=result,real_human_quality_evidence=False))
    print('NATIVE_SMOKE_PASS',mode,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--native-smoke',choices=['photos','existing']);parser.add_argument('--output')
    args,extra=parser.parse_known_args()
    if args.native_smoke:require(bool(args.output),'需要 --output 新目录');native_smoke(args.output,args.native_smoke)
    else:unittest.main(argv=[sys.argv[0]]+extra)
