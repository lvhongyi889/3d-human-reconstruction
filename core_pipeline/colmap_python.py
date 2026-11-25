"""Run native PyCOLMAP operations under the same subprocess limits as COLMAP CLI."""
import json
from pathlib import Path
import sys

import pycolmap as colmap


def run(job):
    operation = job['operation']
    threads = job['threads']
    if operation == 'convert':
        colmap.Reconstruction(job['model']).write_text(job['text'])
    elif operation == 'undistort':
        colmap.undistort_images(job['output'], job['model'], job['images'],
            num_patch_match_src_images=job['sources'],
            undistort_options=colmap.UndistortCameraOptions(max_image_size=job['max_image_size']))
    elif operation == 'fusion':
        options = colmap.StereoFusionOptions(num_threads=threads, min_num_pixels=job['min_pixels'],
            use_cache=True, cache_size=job['cache_gb'], mask_path=job['masks'])
        colmap.stereo_fusion(job['output'], job['workspace'], input_type=job['suffix'], options=options)
    elif operation == 'poisson':
        options = colmap.PoissonMeshingOptions(depth=job['depth'], num_threads=threads, trim=0)
        colmap.poisson_meshing(job['input'], job['output'], options=options)
    elif operation == 'sfm':
        settings = job['settings']
        if settings['gpu'] and not colmap.has_cuda:
            raise RuntimeError('该 PyCOLMAP 构建没有 CUDA，请使用服务器 CPU SfM 配置。')
        device = colmap.Device.cuda if settings['gpu'] else colmap.Device.cpu
        cameras = colmap.CameraMode.SINGLE if settings['single_camera'] else colmap.CameraMode.AUTO
        extraction = colmap.FeatureExtractionOptions(max_image_size=job['max_image_size'], num_threads=threads)
        extraction.sift.max_num_features = settings['max_features']
        colmap.extract_features(job['database'], job['images'], camera_mode=cameras,
            camera_model=settings['camera_model'], reader_options=colmap.ImageReaderOptions(mask_path=job['masks']),
            extraction_options=extraction, device=device)
        colmap.match_exhaustive(job['database'], colmap.FeatureMatchingOptions(num_threads=threads), device=device)
        colmap.incremental_mapping(job['database'], job['images'], job['model'],
            options=colmap.IncrementalPipelineOptions(num_threads=threads))
    else:
        raise ValueError(f'Unknown COLMAP operation: {operation}')


if __name__ == '__main__':
    run(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')))
