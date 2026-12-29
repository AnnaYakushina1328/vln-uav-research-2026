from pathlib import Path
import sys, json
sys.path.insert(0,str(Path(__file__).parent))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from aerial_benchmark import make_city,navigate,observe,SCENARIOS,METHODS,CLR,WORLD
ROOT=Path(__file__).resolve().parents[1]
output=ROOT/'figures';output.mkdir(exist_ok=True)
report=json.loads((ROOT/'results/summary.json').read_text(encoding='utf-8'))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,'axes.labelsize':10})
fig,axes=plt.subplots(1,2,figsize=(13.8,5.6),sharey=False)
lab={'clear':'Однозначная цель','distractors':'Похожие здания','occluded':'Перекрытие','altitude':'Разная высота'}
colors=['#8a98ab','#147d70','#c59142','#234976']
labels={'visual':'Только визуальный','spatial':'+ пространственная связь','memory':'+ память','full':'Связь + память'}
xx=np.arange(len(SCENARIOS)); offset=.2
for ax,key,title,ylim,yticks,suffix in [
 (axes[0],'sr','Доля успешных маршрутов (SR)',105,np.arange(0,101,20),'%'),
 (axes[1],'spl','Успех с учётом длины пути (SPL)',1.05,np.arange(0,1.01,.2),'')]:
 for i,m in enumerate(METHODS):
  arr=np.array([report['scenarios'][s][m][key] for s in SCENARIOS],float)
  if key=='sr':arr=arr*100
  bars=ax.bar(xx+(i-1.5)*offset,arr,offset*.94,label=labels[m],color=colors[i],zorder=3)
  for b,v in zip(bars,arr):
   if m in ('visual','full'):
    mark=f'{v:.0f}%' if key=='sr' else f'{v:.2f}'
    ax.annotate(mark,(b.get_x()+b.get_width()/2,b.get_height()),xytext=(0,3),textcoords='offset points',ha='center',va='bottom',fontsize=7,color='#2f3541',rotation=90 if key=='sr' else 0)
 ax.set_ylim(0,ylim)
 ax.set_yticks(yticks)
 ax.set_xticks(xx,[lab[s] for s in SCENARIOS],rotation=12,ha='right')
 ax.set_title(title,fontsize=12,pad=14)
 ax.grid(axis='y',alpha=.20,zorder=0)
 ax.set_axisbelow(True)
ax=axes[0];ax.set_ylabel('Успешность, %')
axes[1].set_ylabel('SPL, от 0 до 1')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.015),ncol=4,fontsize=9,frameon=False)
fig.suptitle(f"{report['meta']['per_scenario'] * len(SCENARIOS)} синтетических сцен, {len(METHODS)} варианта метода",fontsize=13,y=1.08)
fig.text(.5,-.015,'Геометрия дороги известна spatial и full; данные условного стенда.',ha='center',fontsize=9,color='#51545b')
fig.tight_layout(rect=(0,.03,1,.93))
fig.savefig(output/'comparison.png',dpi=210,bbox_inches='tight');plt.close(fig)

# Separate success-rate chart for use when the page width is limited.
fig,ax=plt.subplots(figsize=(11.5,5.1))
for i,m in enumerate(METHODS):
 arr=np.array([report['scenarios'][s][m]['sr']*100 for s in SCENARIOS])
 bars=ax.bar(xx+(i-1.5)*offset,arr,offset*.94,label=labels[m],color=colors[i],zorder=3)
 for b,v in zip(bars,arr):ax.annotate(str(round(v))+'%',(b.get_x()+b.get_width()/2,v),xytext=(0,2),textcoords='offset points',ha='center',fontsize=8)
ax.set_ylim(0,110);ax.set_yticks(np.arange(0,101,20));ax.set_ylabel('Успешные маршруты, %');ax.set_xticks(xx,[lab[s] for s in SCENARIOS]);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
ax.legend(loc='upper center',ncol=4,fontsize=8,bbox_to_anchor=(.5,1.13));fig.tight_layout();fig.savefig(output/'success_rate.png',dpi=200,bbox_inches='tight');plt.close(fig)

for idx,scenario in enumerate(['distractors','occluded']):
 city=make_city(2026+SCENARIOS.index(scenario)*100000+idx,scenario)
 fig,ax=plt.subplots(figsize=(8.4,7.0));ax.set_xlim(0,320);ax.set_ylim(320,0);ax.set_aspect('equal')
 ax.axhspan(city.road_y-8,city.road_y+8,color='#92989e',alpha=.7)
 ax.axhline(city.road_y,color='white',ls='--',lw=1)
 for obj in city.objects:
  xx,yy=obj['xy'];c=np.array(CLR[obj['color']])/255
  ax.add_patch(patches.Rectangle((xx-obj['size']/2,yy-obj['size']/2),obj['size'],obj['size'],color=c,ec='#333333',lw=1))
  if obj['id']==city.target_id:ax.plot(xx,yy,marker='*',ms=19,color='#f0c14f',mec='black',label='Правильная цель')
 for m,style in [('visual','--'),('full','-')]:
  r=navigate(city,m,True);tr=np.asarray(r['trajectory']);
  ax.plot(tr[:,0],tr[:,1],ls=style,lw=2.8,label=f"{m}: успех={r['success']}",alpha=.88)
  ax.plot(tr[-1,0],tr[-1,1],marker='X',markersize=9)
 ax.plot(*city.start,'o',color='black',label='Старт',ms=9)
 ax.set_title('Траектории в синтетическом сценарии: '+lab[scenario]);ax.legend(loc='upper right',fontsize=9)
 ax.set_xlabel('x, условные единицы');ax.set_ylabel('y, условные единицы');ax.grid(alpha=.12)
 fig.tight_layout();fig.savefig(output/f'route_{scenario}.png',dpi=170);plt.close(fig)

city=make_city(2026+100000,'distractors')
# Demonstration viewpoint near the goal; not a claim about an initial camera frame.
center=np.asarray(city.objects[city.target_id]['xy'],float)
pos=np.r_[center + np.array([-24., -26.]),city.altitude]
frame,_=observe(city,pos,0)
from PIL import Image
Image.fromarray(frame).resize((576,576)).save(output/'camera_example.png')

fig,ax=plt.subplots(figsize=(11.5,2.25));ax.set_xlim(0,11.5);ax.set_ylim(0,2.2);ax.axis('off')
items=['Фиксированная\nцель','RGB-кадр','Детектор\nкрыш','Оценка\nкандидатов','Память\nнаблюдений','Выбор\nточки']
for i,label in enumerate(items):
    x=.08+i*1.91
    ax.add_patch(patches.FancyBboxPatch((x,.55),1.65,.94,boxstyle='round,pad=0.09',facecolor='#e8edf4',edgecolor='#27527d',lw=1.1))
    ax.text(x+.825,1.02,label,ha='center',va='center',fontsize=9.2)
    if i<5:ax.annotate('',(x+1.84,1.02),(x+1.70,1.02),arrowprops=dict(arrowstyle='->',color='#27527d',lw=1.7))
fig.tight_layout();fig.savefig(output/'architecture.png',dpi=185);plt.close(fig)
# Sensitivity to the road-coordinate error (separate protocol).
diagnostic = json.loads((ROOT / 'results' / 'road_uncertainty.json').read_text(encoding='utf-8'))['results']
bias = [int(x) for x in diagnostic]
success = [diagnostic[str(x)]['sr'] * 100 for x in bias]
fig, ax = plt.subplots(figsize=(8.2, 4.2))
ax.plot(bias, success, marker='o', linewidth=2.5, color='#234976')
for x, y in zip(bias, success):
    ax.annotate(f'{y:.1f}%'.replace('.', ','), (x, y), textcoords='offset points',
                xytext=(0, 8), ha='center', fontsize=10)
ax.set(xlabel='Ошибка координаты дороги, усл. ед.', ylabel='Доля успешных маршрутов, %',
       ylim=(0, 112), xticks=bias, yticks=np.arange(0, 101, 20))
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(output / 'road_sensitivity.png', dpi=210, bbox_inches='tight')
plt.close(fig)
print('Figures saved to', output)
