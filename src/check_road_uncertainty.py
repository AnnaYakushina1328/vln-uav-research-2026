"""Out-of-sample sensitivity to a biased road map (limited synthetic diagnostic)."""
import csv, json
from pathlib import Path
from aerial_benchmark import make_city, navigate
ROOT=Path(__file__).resolve().parents[1]

def main():
    (ROOT / "results").mkdir(exist_ok=True)
    biases=[0,15,30,45,60]
    scenarios=['distractors','occluded','altitude']
    rows=[]
    for j,scenario in enumerate(scenarios):
        for i in range(10):
            city=make_city(8001+j*100000+i,scenario)
            for bias in biases:
                r=navigate(city,'full',road_map_bias=bias)
                rows.append({'scenario':scenario,'seed':city.seed,'bias':bias,'success':r['success'],'spl':r['spl'],'steps':r['n_steps']})
    out=ROOT/'results'/'road_uncertainty.csv'
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    report={str(bias):{'n':len([r for r in rows if r['bias']==bias]),'success':sum(r['success'] for r in rows if r['bias']==bias),'sr':round(sum(r['success'] for r in rows if r['bias']==bias)/len([r for r in rows if r['bias']==bias]),4),'spl':round(sum(r['spl'] for r in rows if r['bias']==bias)/len([r for r in rows if r['bias']==bias]),4)} for bias in biases}
    (ROOT/'results'/'road_uncertainty.json').write_text(json.dumps({'protocol':'10 independent scenes per challenge type; same seeds for every bias; only internal map road coordinate perturbed, rendered scene unchanged','bias_units':'synthetic map units, positive shift of estimated road coordinate','results':report},ensure_ascii=False,indent=2),encoding='utf-8')
    print(report)

if __name__ == "__main__":
    main()
