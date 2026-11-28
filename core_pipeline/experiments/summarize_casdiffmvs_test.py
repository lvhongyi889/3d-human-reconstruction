"""Validate and summarize the frozen test run, without changing its weights."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'results/demo_2_Cas'
OUTPUT=ROOT/'outputs/demo_2_Cas_report'


def main():
    global WORK, OUTPUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,default=WORK)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    WORK,OUTPUT=args.release,args.output
    OUTPUT.mkdir(parents=True,exist_ok=True)
    result=json.loads((WORK/'test/result.json').read_text())
    expected=set(json.loads((WORK/'splits/test.json').read_text()))
    assert result['status']=='completed' and result['test_scans']==56 and result['reference_views']==2016
    assert result['checkpoint_sha256']=='b0f25ecfe1334d7876c280af9086ee2b9b08ae739f88e83e7a9e58f0fe2a0c12'
    assert result['weights_modified'] is False and result['test_used_for_training'] is False
    trained=json.loads((WORK/'training/manifest.json').read_text())
    assert expected.isdisjoint(trained['splits']['train'])
    assert expected.isdisjoint(trained['splits']['validation'])
    assert expected==set(trained['splits']['test'])
    assert result['protocol']['options']==trained['options']
    for model in ('official','fine_tuned'):
        row=result[model]
        assert set(row['by_scan'])==expected and len(row['per_view'])==2016
        assert len({(r['scan'],r['reference']) for r in row['per_view']})==2016
        assert row['overall']['valid_fraction']==1.
        assert {r['elevation'] for r in row['per_view']}=={-25,0,25}
        assert all(np.isfinite(r['absrel']) for r in row['per_view'])
    baseline=result['official']['overall']
    final=result['fine_tuned']['overall']
    regressions=sorted((r for r in result['paired_by_scan'] if r['absrel_relative_reduction_pct']<0),
                       key=lambda r:r['absrel_relative_reduction_pct'])
    summary=dict(test_scans=56,reference_views=2016,width_height=[768,1024],
        official=baseline,fine_tuned=final,relative_error_reduction_pct=result['relative_error_reduction_pct'],
        improved_scans=result['improved_scans'],regressed_absrel_scans=[r['scan'] for r in regressions],
        within_1pct_gain_percentage_points=100*(final['within_1pct']-baseline['within_1pct']),
        checkpoint_sha256=result['checkpoint_sha256'],weights_modified=False,test_used_for_training=False,
        prediction_artifact_layout='{official,fine_tuned}/predictions/<scan>/<view>.npy',
        evaluation_scope='Calibrated synthetic-render depth evaluation; no mesh or real-photo accuracy claim',
        identity_scope='Disjoint scan IDs; real-person identity mapping is unavailable',
        extra_metric_definition='Extra MAE/RMSE/P95 are per-view statistics averaged within scans, then across scans; mean P95 is not a pooled-pixel percentile')
    (OUTPUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['CasDiffMVS：56个独立测试扫描评估结果','',
        '数据：既定test56，2016组参考视角，768×1024，每参考图4张固定源图。',
        '对比：官方预训练权重 vs 训练完成后锁定的最佳权重。',
        '权重和推理参数在测试上传前冻结；逐视角使用相同扩散噪声种子；无测试调参。',
        '所有指标采用前景GT有效区域；轮廓为前景内侧5像素欧氏距离带。',
        '主要结果先按扫描汇总，再对56个扫描等权平均。','',
        '指标 | 官方权重 | 微调权重 | 误差相对下降',]
    for key,label in [('absrel','整体AbsRel'),('contour_absrel','轮廓AbsRel'),('interior_absrel','内部AbsRel')]:
        lines.append(f'{label} | {baseline[key]:.9f} | {final[key]:.9f} | {result["relative_error_reduction_pct"][key]:.2f}%')
    lines += ['',f'前景相对误差≤1%的比例：{100*baseline["within_1pct"]:.3f}% → {100*final["within_1pct"]:.3f}%。',
        f'前景深度有效率：{100*baseline["valid_fraction"]:.2f}% → {100*final["valid_fraction"]:.2f}%。',
        f'整体AbsRel改善扫描数：{result["improved_scans"]["absrel"]}/56。',
        '整体AbsRel退步编号：'+(', '.join(summary['regressed_absrel_scans']) or '无'),'','各扫描结果：']
    for row in result['paired_by_scan']:
        lines.append(f'{row["scan"]}: {row["official"]["absrel"]:.8f} → {row["fine_tuned"]["absrel"]:.8f}; 相对改善 {row["absrel_relative_reduction_pct"]:.2f}%')
    lines += ['','边界：按扫描编号隔离，未核实真实人物身份分组。',
        '本结果衡量已标定合成渲染图的深度；尚未进行本测试集的网格重建或真实照片评估。',
        'PoinTr-PM产出与part3均未使用。',
        '最佳权重SHA256：'+result['checkpoint_sha256']]
    (OUTPUT/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(15.5,5.0),layout='constrained')
    colors=('#8797A5','#087E8B')
    keys=['absrel','contour_absrel','interior_absrel'];x=np.arange(3)
    axes[0].bar(x-.18,[100*baseline[k] for k in keys],width=.36,color=colors[0],label='Official')
    axes[0].bar(x+.18,[100*final[k] for k in keys],width=.36,color=colors[1],label='Fine-tuned')
    axes[0].set_xticks(x,['Overall','Contour','Interior'])
    axes[0].set_ylabel('Scan-macro AbsRel (%)')
    axes[0].set_title('Mean depth error',fontweight='bold')
    axes[0].legend(frameon=False)
    scans=sorted(expected)
    a=np.array([result['official']['by_scan'][s]['absrel'] for s in scans])*100
    b=np.array([result['fine_tuned']['by_scan'][s]['absrel'] for s in scans])*100
    limit=max(a.max(),b.max())*1.08
    axes[1].plot([0,limit],[0,limit],ls='--',lw=1,color='#9CA6AF')
    better=b<a
    axes[1].scatter(a[better],b[better],s=30,c=colors[1],alpha=.8,label='Improved')
    if (~better).any():axes[1].scatter(a[~better],b[~better],s=35,c='#D66B3D',label='Not improved')
    axes[1].set(xlim=(0,limit),ylim=(0,limit),xlabel='Official AbsRel (%)',ylabel='Fine-tuned AbsRel (%)')
    axes[1].set_title(f'Paired scans: {better.sum()}/56 improved',fontweight='bold')
    axes[1].legend(frameon=False)
    for i,(name,color) in enumerate(zip(('official','fine_tuned'),colors)):
        values=[100*result[name]['by_elevation'][str(e)]['absrel'] for e in (-25,0,25)]
        axes[2].bar(x+(i-.5)*.36,values,width=.36,color=color,label=name)
    axes[2].set_xticks(x,['-25 deg','0 deg','+25 deg'])
    axes[2].set_ylabel('Mean per-view AbsRel (%)')
    axes[2].set_title('Camera elevation',fontweight='bold')
    for ax in axes:ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('CasDiffMVS | held-out test: 56 scans, 2,016 references | 768 x 1024',fontsize=14,fontweight='bold')
    fig.savefig(OUTPUT/'test_comparison.png',dpi=180,facecolor='white')
    fig.savefig(OUTPUT/'test_comparison.svg',facecolor='white')
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
