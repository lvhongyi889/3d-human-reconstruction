"""Prepare the native 1K, 36-view plan and reproducible camera schedules."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent
PRIOR_REVISION = PREVIOUS / 'revision2_4k36_sfm'
ROOT = PREVIOUS.parents[1]
DATA = ROOT / 'data/thuman21_model/person_packages'
BASES = (25, 0, -25)
WIDTH, HEIGHT = 768, 1024
MICROBATCH, ACCUMULATION = 2, 4
COUNT_CHOICES = [counts for counts in itertools.permutations(range(9, 16), 3) if sum(counts) == 36]


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(scan):
    seed = int(hashlib.sha256(('casdiffmvs-4k36-sfm-v2:20261203:' + scan).encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    counts = rng.choice(COUNT_CHOICES)
    views, layers = [], []
    for base, count in zip(BASES, counts):
        for attempt in range(10000):
            weights = [rng.uniform(.75, 1.25) for _ in range(count)]
            gaps = [360 * weight / sum(weights) for weight in weights]
            if min(gaps) >= 12 and max(gaps) <= 50:
                break
        else:
            raise RuntimeError(f'Cannot construct overlap-preserving irregular azimuths: {scan}')
        offset = rng.uniform(0, 360)
        yaw = offset
        angles = []
        for gap in gaps:
            angles.append(yaw % 360)
            yaw += gap
        angles.sort()
        ring_views = []
        for azimuth in angles:
            row = dict(name=f'view_{len(views):03d}.png', ring_baseline_degrees=base,
                       elevation_degrees=base + rng.uniform(-10, 10), azimuth_degrees=azimuth)
            views.append(row)
            ring_views.append(row['name'])
        layers.append(dict(baseline_degrees=base, view_count=count, views=ring_views,
                           minimum_azimuth_gap_degrees=min(gaps), maximum_azimuth_gap_degrees=max(gaps)))
    assert len(views) == 36 and len({view['name'] for view in views}) == 36
    assert sum(layer['view_count'] for layer in layers) == 36
    assert len({layer['view_count'] for layer in layers}) == 3
    assert all(abs(view['elevation_degrees'] - view['ring_baseline_degrees']) <= 10 for view in views)
    return dict(scan=scan, seed=seed, width_height=[WIDTH, HEIGHT], layers=layers, views=views,
                usage='Rendering RGB and reproducibility audit only; do not supply these angles or renderer cameras to training SfM')


def main():
    groups = load(DATA / 'groups.json')
    by_person = {group['person']: group for group in groups}
    assignments, summaries = {}, {}
    for name in ('train', 'validation', 'test'):
        people = load(PREVIOUS / 'splits' / (name + '_persons.json'))
        scans = sorted(scan for person in people for scan in by_person[person]['scans'])
        assert scans == load(PREVIOUS / 'splits' / (name + '.json'))
        write(OUT / 'splits' / (name + '_persons.json'), people)
        write(OUT / 'splits' / (name + '.json'), scans)
        assignments[name] = dict(persons=people, scans=scans)
        summaries[name] = dict(person_groups=len(people), scans=len(scans), reference_views_36=len(scans)*36,
            scan_list_sha256=sha(OUT / 'splits' / (name + '.json')))
    assert [summaries[name]['person_groups'] for name in assignments] == [82,10,11]
    assert set.union(*(set(split['persons']) for split in assignments.values())) == set(by_person)
    for a, b in itertools.combinations(assignments, 2):
        assert not set(assignments[a]['persons']) & set(assignments[b]['persons'])
        assert not set(assignments[a]['scans']) & set(assignments[b]['scans'])
    for group in groups:
        for scan in group['scans']:
            filename = scan + '.json'
            new_schedule = schedule(scan)
            prior_schedule = load(PRIOR_REVISION / 'render_schedules' / filename)
            prior_schedule['width_height'] = [WIDTH, HEIGHT]
            assert prior_schedule == new_schedule, f'Unexpected camera schedule change: {scan}'
            write(OUT / 'render_schedules' / filename, new_schedule)
    write(OUT / 'validation_people_and_scans.json', sorted(
        [by_person[person] for person in assignments['validation']['persons']],
        key=lambda row:int(row['person'].split('_')[-1])))
    roles = {person: name for name, split in assignments.items() for person in split['persons']}
    write(OUT / 'person_assignments.json', [dict(person=group['person'], role=roles[group['person']],
          scan_count=len(group['scans']), reference_view_count=len(group['scans'])*36,
          zip=group['zip'], scans=group['scans']) for group in sorted(groups,
          key=lambda row:int(row['person'].split('_')[-1]))])
    write(OUT / 'partition_summary.json', summaries)
    train_views = summaries['train']['reference_views_36']
    effective_batch = MICROBATCH * ACCUMULATION
    per_epoch = math.ceil(train_views / effective_batch)
    plan = dict(revision='v3-native1k-36-irregular-sfm',
        status='supervision_confirmed_preparation_and_training_not_started',
        data_scope='All 103 supplied person groups and all 811 scans; 103 is the full pool, with mutually exclusive training, validation and test roles',
        splits=summaries,
        rendering=dict(resolution_wh=[WIDTH, HEIGHT], references_per_scan=36,
            baseline_elevations_degrees=list(BASES), per_image_elevation_jitter_degrees=[-10,10],
            layer_counts='Uniformly choose an ordered distinct-count triple in 9..15 whose sum is 36',
            azimuth_sampling='Independent random full-ring offset; normalize random weights in [0.75,1.25] to circular gaps summing to 360 degrees',
            allowed_azimuth_gaps_degrees=[12,50],
            per_scan_schedule='Reuse the approved 36-view angle schedule; render directly at 768 x 1024; keep sampling fixed across epochs',
            emitted_training_assets='RGB only from renderer; renderer cameras, alpha masks and rendered Z depth are not training inputs'),
        estimated_inputs=dict(mask_source='Existing predicted U2Net human segmentation followed by the pipeline mask processing',
            segmentation_settings=dict(model='u2net_human_seg', threshold=160,
                source='Existing complete photo pipeline; record model hash, masks, erosion and all postprocessing'),
            camera_source='COLMAP SfM from predicted-mask-gated RGB; never load renderer K/R/t',
            camera_model='PINHOLE; shared intrinsics within a scan because the renderer lens stays fixed',
            undistortion='Existing RGB and mask undistortion; persist per-image adjusted K and actual image dimensions',
            quality_gates=dict(registered_views=36,minimum_shared_source_views=4,
                suggested_median_reprojection_error_max_pixels=1.0,
                note='Proposed thresholds to verify in the preparation pilot; report failures without silently replacing or leaking identities'),
            normalization='Divide SfM translations, sparse points, dense pseudo-depth and depth bounds by the same robust foreground sparse-depth scale',
            normalization_reference='Median positive per-observation foreground sparse Z, computed per scan; preserve the scale factor for export',
            pixel_convention='Preserve the pipeline 0.5 pixel-center convention; convert exactly once for CasDiffMVS integer-center projection matrices',
            sources_per_reference=4, source_ranking='Shared foreground SfM tracks plus nonzero baseline',
            depth_range_source='Robust positive foreground SfM Z-depth quantiles plus margin',
            sparse_z='For each observed foreground 3D point X, Z=(R*X+t)[2]; valid only at triangulated observations'),
        depth_supervision=dict(decision='Confirmed by user: offline COLMAP PatchMatch MVS dense pseudo-depth',
            selected_method='offline_colmap_patchmatch_mvs',
            user_confirmation_date='2026-12-03',
            constraint='SfM alone provides sparse geometry and search bounds, not dense per-pixel depth labels',
            method='Run offline COLMAP PatchMatch MVS at native 1K after SfM and undistortion; freeze high-confidence multiview-consistent dense pseudo-depth',
            original_dense_supervised_loss_usable_without_adaptation=False,
            teacher_is_ground_truth=False, own_student_predictions_as_only_labels=False,
            incomplete_depth_handling='Valid supervision masks are required at every pyramid stage. Outside accepted pixels use detached current/initial disparity only to construct finite diffusion inputs; exclude these pixels from depth and confidence losses. Never treat zero-filled holes as observed depth.',
            teacher_configuration='Teacher version, thresholds, selected views, masks and cache hashes are frozen before model training; new test identities are never used to tune them',
            offline_generation=dict(input='Predicted masks and SfM-estimated undistorted cameras/RGB',
                resolution_wh=[WIDTH, HEIGHT], max_image_size=HEIGHT,
                geometric_consistency=True, filter_enabled=True,
                source_views_per_reference=4,
                depth_bounds='Derived from foreground SfM landmarks, in the same normalized coordinate units as camera translations',
                output_quantity='Positive finite camera-Z depth',
                scene_status='Generation not started; no pseudo-depth cache has been frozen yet'),
            teacher_coverage_audit='Report coverage against the predicted person mask per view, scan, person and ring; report failed views explicitly',
            proposed_pseudo_label_filter=dict(minimum_different_views=3,reprojection_error_max_pixels=1.0,
                support_count_definition='At least 3 distinct cameras total, including the reference and at least 2 source cameras',
                relative_depth_difference_max=0.01, predicted_foreground_required=True,
                positive_finite_depth_required=True, in_search_range_required=True,
                confidence_policy='Use COLMAP built-in filtering and explicit geometric support; save support counts and residuals for audit',
                threshold_status='Initial proposal; check on train-only preparation pilot, then freeze before validation/test preparation and student training',
                missing_and_low_confidence_pixels='Exclude from supervised loss; do not label holes as measured zero depth')),
        training=dict(initialization='Official BlendedMVG checkpoint; previous THuman-finetuned weights not used',
            official_checkpoint_sha256='ffb694f960ebf05d221adb7cfee6b483bdb322bcd6b9598ad48c6776d1243fdf',
            upstream_commit='cd10d5c282a9cabd45a2f64598cd2b990b408d35',
            native_full_frame_resolution_wh=[WIDTH, HEIGHT], resized_input=False,tiled_input=False,
            microbatch=MICROBATCH, accumulation=ACCUMULATION,effective_batch=effective_batch,
            precision='FP32 with TF32 where supported, matching demo_2_Cas',
            memory_fallback='If batch 2 fails the memory probe, try microbatch 1 and accumulate 8 while keeping full frames and effective batch 8',
            loss='Original multi-stage inverse-depth and confidence losses evaluated on valid pseudo-label pixels, with per-stage validity masks',
            final_partial_batch='Retain the final four references per full epoch and normalize by their actual count',
            memory_and_speed_gate='At least 20 consecutive full-resolution optimizer updates before launching the full dataset; measure actual peak VRAM and seconds/update',
            frozen_encoder_pilot_updates=100,pilot_learning_rate=1e-5,
            optimizer='AdamW',weight_decay=1e-4,feature_encoder_learning_rate=2e-6,other_learning_rate=1e-5,
            warmup_updates=100,lr_schedule='Cosine to 10% of initial rates',gradient_clip_norm=2,freeze_batchnorm_statistics=True,
            main_epochs_max=4, updates_per_epoch=per_epoch, main_updates_max=4*per_epoch,
            checkpoint_interval_updates=100, monitoring_validation_interval_updates=250,
            monitoring_validation_reference_views=120,
            monitoring_validation_sampling='Fixed four cameras per baseline ring for one preselected scan from each of the 10 validation people',
            full_validation_interval_updates=1000, full_validation_reference_views=2916,
            full_validation_at_last_update=True,
            early_stopping_full_validation_patience=4,
            validation_selection='Use person-group macro pseudo-label agreement and coverage/multiview consistency; do not label pseudo-depth agreement as independent GT accuracy'),
        execution_stages=[
            dict(stage='review', action='Offline COLMAP MVS supervision confirmed; retain the reviewed split. Rendering, preparation and training have not started'),
            dict(stage='asset_audit', action='Verify ZIP CRC, parse meshes/materials, check coordinate up-axis per model and confirm the existing identity groups'),
            dict(stage='data_pilot', action='On a fixed train-only subset, test irregular RGB rendering, predicted masks, SfM and offline depth preparation; finalize quality gates before validation/test preparation'),
            dict(stage='dataset_preparation', action='Generate exactly 36 native 1K RGBs per scan, estimate masks and cameras from RGB, then compute and freeze the filtered 1K camera-Z pseudo-depth labels'),
            dict(stage='backward_probe', action='Verify 20 consecutive full-frame optimizer updates with batch 2 and accumulation 4 on a fixed training-only subset. Record finite gradients, peak reserved VRAM and speed. Discard probe weights'),
            dict(stage='official_validation_baseline', action='Evaluate the official checkpoint on fixed validation inputs and fixed valid masks before updating the student'),
            dict(stage='frozen_encoder_pilot', action='Train 100 optimizer updates; review loss finiteness, pseudo-label agreement, coverage and multiview consistency'),
            dict(stage='main_training', action='Unfreeze features with smaller LR; at most four complete epochs and 11540 main updates; select solely on validation'),
            dict(stage='independent_test', action='Freeze the chosen checkpoint and run 89 scans / 3204 views once; compare with official checkpoint under identical inputs, masks and random seeds'),
            dict(stage='delivery', action='Run the full 1K RGB-to-masks-to-SfM-to-CasDiffMVS-to-fusion-to-Poisson-to-textures workflow on preselected test cases and export checkpoint, logs, source snapshot, manifests, previews and ZIP')],
        resources=dict(preferred_gpu_vram_gb=[24,32], host_ram_gb=64,suggested_free_disk_gib=[250,400],
            previous_probe='demo_2_Cas native 1K measured 12802 MiB peak reserved for batch 2; repeat with the new labels and hardware',
            raw_float32_depth_gib=811*36*WIDTH*HEIGHT*4/1024**3,
            disk_policy='Process dense-MVS caches scan by scan, compress accepted depth/mask/confidence labels; do not accumulate all uncompressed normal/depth maps',
            duration='Main-training compute hours = measured seconds per optimizer update * executed updates / 3600. Rendering, SfM, offline teacher, validation and test are additional'),
        evaluation=dict(validation_persons=assignments['validation']['persons'], test_persons=assignments['test']['persons'],
            test_only_after_checkpoint_frozen=True, validation_and_test_schedules_fixed=True,
            no_gt_depth_training_inputs=True, independent_accuracy_not_claimed_from_pseudo_labels=True,
            primary_metric='Per-view fixed-valid-pixel relative depth error, averaged within each scan, then within each person, then equally over people',
            depth_report_name='Pseudo-depth agreement metrics, not ground-truth accuracy',
            contour_band_pixels=5, contour_reason='Use the same 5-pixel inner foreground band as demo_2_Cas at 1K, restricted to accepted pseudo-label pixels',
            mask_coverage_report='Also report pseudo-depth support and model-valid coverage over the full predicted person mask to expose missing contour/detail supervision',
            baseline_regression_guard='On the same frozen validation masks, contour/interior pseudo-depth error must not exceed official baseline by more than 2%; numerical thresholds are fixed before selecting weights',
            heldout_view_note='Photometric monitoring should use views not used in each sample forward; predicted masks and visibility checks must gate invalid/occluded pixels'),
        exclusions=dict(pointr_weights=False,pointr_completion_outputs=False,pointr_pseudo_labels=False),
        pseudo_label_cache=dict(status='not_generated', labels_immutable_during_training=True,
            per_view_assets=['camera_z_depth', 'valid_supervision_mask', 'geometric_support_count', 'consistency_residuals'],
            freeze_manifest_fields=['scan_and_person_role', 'RGB_and_predicted_mask_SHA256', 'SfM_camera_and_undistortion_SHA256',
                'COLMAP_version_or_build', 'PatchMatch_options', 'source_view_list', 'normalized_depth_bounds',
                'filter_thresholds', 'depth_and_validity_SHA256', 'foreground_coverage_by_view'],
            training_behavior='Read frozen offline labels only; no online relabeling with student weights',
            failure_policy='Record failed registration, inadequate source support and missing labels explicitly; never silently move people between splits'),
        pending_decisions=[])
    write(OUT / 'training_plan.json', plan)
    schedules = sorted((OUT / 'render_schedules').glob('*.json'))
    assert len(schedules) == 811
    audit = dict(person_groups=103,scans=811,person_groups_disjoint=True,all_scans_assigned_once=True,
        schedules_verified=len(schedules),total_planned_rgb_views=len(schedules)*36,
        plan_only=True,rendering_started=False,training_started=False,
        depth_supervision_choice_pending=False,selected_depth_supervision=plan['depth_supervision']['selected_method'],
        pseudo_label_cache_generated=False,
        person_mapping_sha256=sha(DATA / 'groups.json'),
        training_plan_sha256=sha(OUT / 'training_plan.json'),
        schedule_sha256={path.name:sha(path) for path in schedules})
    write(OUT / 'proposal_verification.json', audit)
    print(json.dumps(dict(status=plan['status'], splits=summaries, schedules=811,
        total_rgb_views=811*36, main_updates_max=4*per_epoch,
        example_0000=[(layer['baseline_degrees'],layer['view_count']) for layer in schedule('0000')['layers']]),indent=2))


if __name__ == '__main__':
    main()
