"""Create manuscript displays from saved out-of-fold predictions only."""
from pathlib import Path
import json, hashlib, csv, platform, shutil, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'revision_evidence'; OUT=ROOT/'figure_package'; OUT.mkdir(exist_ok=True)
(ROOT/'figure_output').mkdir(exist_ok=True)
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,v): (OUT/name).write_text(json.dumps(v,indent=2)+'\n')
for name,h in read(SRC/'EVIDENCE_SHA256.json').items(): assert sha(SRC/name)==h,name
c=read(SRC/'frozen/config.json'); models=c['models']; analysis={}; rows=[]; classrows=[]
postzip=ROOT/'figure_sources/BiSPM_Postgate_Descriptive_Audit.zip'
with zipfile.ZipFile(postzip) as z:
 prefix='BiSPM_Postgate_Descriptive_Audit/'
 pm=json.loads(z.read(prefix+'MANIFEST.json'))
 for name,hsh in pm.items(): assert hashlib.sha256(z.read(prefix+name)).hexdigest()==hsh,name
 post=json.loads(z.read(prefix+'results/ANALYSIS.json'))
assert post['source_completion_sha256']==sha(SRC/'source/RECOVERY_COMPLETE.json')
idx=np.random.default_rng(post['bootstrap_seed']).integers(0,256,(post['bootstrap_resamples'],256))
for mode in ['heterogeneous','homogeneous']:
 base=SRC/'source'/mode; keys=read(base/'ROW_KEYS.json'); result=read(base/'RESULT.json')
 assert len(keys)==17920 and set(map(tuple,keys))=={(m,g,r) for m in models for g in range(256) for r in range(10)}
 y=np.array([models.index(k[0]) for k in keys]); groups=np.array([k[1] for k in keys])
 stats={}; losses={}; gm={}; cms={}
 with np.load(base/'predictions.npz',allow_pickle=False) as a:
  for name in a.files:
   p=a[name]; assert p.shape==(17920,7) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
   q=np.maximum(p,c['probability_floor']);q/=q.sum(1,keepdims=True)
   loss=-np.log(q[np.arange(len(y)),y]); losses[name]=loss
   gm[name]=np.array([loss[groups==g].mean() for g in range(256)])
   cm=np.zeros((7,7),dtype=int);np.add.at(cm,(y,p.argmax(1)),1);cms[name]=cm
   assert abs(loss.mean()-result['losses'][name])<1e-12
   stats[name]={'loss':float(loss.mean()),'accuracy':float(np.trace(cm)/len(y))}
   rows.append([mode,name,stats[name]['loss'],stats[name]['accuracy']])
 ablations={}
 for family,name in [('C10','SD'),('D','SC10'),('S','DC10')]:
  diff=gm[name]-gm['joint']; ci=np.quantile(diff[idx].mean(1),[.025,.975])
  ablations[family]={'loss_increase':float(diff.mean()),'interval':ci.tolist()}
  assert np.allclose(ci,post['modes'][mode]['ablations'][family]['interval'],rtol=0,atol=1e-12)
 for k,m in enumerate(models):
  gap=float((losses['joint'][y==k]-losses['benchmark'][y==k]).mean())
  classrows.append([mode,m,float(cms['joint'][k,k]/2560),float(cms['benchmark'][k,k]/2560),gap,gap/7,float(gap/7/(stats['joint']['loss']-stats['benchmark']['loss']))])
 analysis[mode]={'predictors':stats,'ablations':ablations,'confusion':{n:cms[n].tolist() for n in ['joint','benchmark']},'gate_record':result['gate'],'R_interval':result['R_interval'],'K_interval':result['K_interval_conditional']}
save('DISPLAY_DATA.json',analysis)
for name,header,data in [('predictor_performance.csv',['mode','predictor','log_loss','accuracy'],rows),('class_comparison.csv',['mode','class','joint_recall','benchmark_recall','class_mean_loss_gap','contribution_to_total_gap','share_of_total_gap'],classrows)]:
 with (OUT/name).open('w',newline='') as f: w=csv.writer(f);w.writerow(header);w.writerows(data)
print('Ablations:',analysis['heterogeneous']['ablations'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
blue='#176B87'; orange='#B85B26'; gray='#6B7280'
def export(fig,name):
 for ext in ['png','pdf','svg']: fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
 plt.close(fig)
h=analysis['heterogeneous']
fig,axs=plt.subplots(1,2,figsize=(9.2,3.8),gridspec_kw={'width_ratios':[1.15,1]})
names=['standard','best_single','repeated','joint','benchmark'];labels=['Standard','Best single family','Repeated conditions','Joint S/D/C10','Behavioral benchmark']
v=[h['predictors'][n]['loss'] for n in names]
axs[0].barh(labels,v,color=[gray,gray,gray,blue,orange]);axs[0].invert_yaxis();axs[0].set_xlim(0,1.1);axs[0].set_xlabel('Held-out log loss (nats; lower is better)');axs[0].set_title('A   Primary predictor comparison',loc='left',fontweight='bold')
for i,x in enumerate(v): axs[0].text(x+.015,i,f'{x:.3f}',va='center',fontsize=9)
for i,mode in enumerate(['heterogeneous','homogeneous']):
 a=analysis[mode]; k=a['gate_record']['K']*100;lo,hi=np.array(a['K_interval'])*100
 axs[1].errorbar(k,i,xerr=[[k-lo],[hi-k]],fmt='o',color=blue if i==0 else gray,capsize=4)
 axs[1].text(k,i+.17,f'{k:.2f}%',ha='center',fontsize=9)
axs[1].axvline(70,color=orange,ls='--',label='Frozen point requirement: 70%');axs[1].set_yticks([0,1],['Primary','Sensitivity']);axs[1].set_ylim(1.55,-.5);axs[1].set_xlim(57,76);axs[1].set_xlabel('Benchmark retention K (%)');axs[1].set_title('B   Retention requirement not met',loc='left',fontweight='bold');axs[1].legend(loc='lower left',fontsize=8,frameon=False)
fig.tight_layout(w_pad=2);export(fig,'Figure_1_Performance_and_retention')
fig,ax=plt.subplots(figsize=(7.5,3.3))
for i,family in enumerate(['C10','D','S']):
 a=h['ablations'][family];x=a['loss_increase'];lo,hi=a['interval'];ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',color=blue,capsize=5)
 ax.text(hi+.008,i,f'{x:.5f}',va='center',fontsize=10)
ax.axvline(0,color=gray,lw=1);ax.set_yticks([0,1,2],['Remove C10 (relearning)','Remove D (activity)','Remove S (suppression)']);ax.invert_yaxis();ax.set_xlim(-.008,.30);ax.set_xlabel('Increase in held-out log loss after removing a family (nats)');fig.tight_layout();export(fig,'Figure_2_Probe_ablations')
fig,axs=plt.subplots(1,2,figsize=(9.2,4.1),layout='constrained')
for ax,name,title in zip(axs,['joint','benchmark'],['Joint S/D/C10','Behavioral benchmark']):
 cm=np.array(h['confusion'][name]);pc=100*cm/2560;im=ax.imshow(pc,vmin=0,vmax=100,cmap='Blues')
 for i in range(7):
  for j in range(7): ax.text(j,i,f'{pc[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white' if pc[i,j]>55 else 'black')
 ax.set_xticks(range(7),models);ax.set_yticks(range(7),models);ax.set_xlabel('Predicted class');ax.set_ylabel('Generating class');ax.set_title(title,fontweight='bold')
fig.colorbar(im,ax=axs,shrink=.8,label='Within generating class (%)');export(fig,'Figure_3_Confusion')

captions=[
('Figure 1. Predictor performance and benchmark retention','Panel A shows primary held-out log loss for 17,920 heterogeneous datasets (256 canonical draws × seven classes × ten repeats). Panel B shows K and conditional 95% grouped-bootstrap intervals for primary and homogeneous sensitivity modes, each with 17,920 datasets. The dashed line is the frozen 70% point requirement. Both point estimates fall below it; the primary computational gate failed. Intervals condition on fitted out-of-fold predictions; no fitting was repeated.','Figure_1_Performance_and_retention'),
('Figure 2. Descriptive leave-one-family-out comparisons','Points show loss of the two-family predictor minus loss of the full joint predictor in the primary mode. Whiskers reproduce the original postgate audit: 5,000 paired resamples of 256 canonical groups, seed 20261011, carrying all classes and repeats. They are pointwise 95% percentile intervals conditional on saved fitted predictions. These are predictive contributions conditional on the other families, not additive causal effects. They are exploratory, not multiplicity-adjusted, and cannot rescue the failed primary gate.','Figure_2_Probe_ablations'),
('Figure 3. Primary class-confusion matrices','Rows identify the generating class; columns identify the predicted class. Each row contains 2,560 datasets and sums to 100% before rounding. Each cell displays its row percentage. Joint and benchmark classifiers were already fitted in the approved recovery; these matrices use saved argmax predictions. M3/M3b mutual errors are 2,132/5,120 (41.64%) for joint and 2,403/5,120 (46.93%) for benchmark. Persistent confusion is not proof of structural nonidentifiability.','Figure_3_Confusion')]
save('CAPTIONS.json',[{'title':t,'caption':p,'file_stem':n} for t,p,n in captions])

doc=Document(ROOT/'revision_output/BiSPM_Manuscript_Draft_v0_2.docx')
doc.paragraphs[2].text='Manuscript draft v0.3 • 13 October 2026'
for p in doc.paragraphs:
 if 'Every listed frozen-input byte hash was rechecked for this revision.' in p.text:
  p.text=p.text.replace('Every listed frozen-input byte hash was rechecked for this revision.','Every listed frozen-input byte hash was rechecked for revision v0.2; v0.3 retains that verified Methods supplement.')
 if p.text.startswith('The joint predictor achieved R'): p.text+=' Figure 1 presents the performance and retention results.'
 if p.text.startswith('Removing each probe family'): p.text+=' Figure 2 displays these descriptive contrasts.'
 if p.text.startswith('M3 and M3b remained'): p.text+=' Figure 3 displays the corresponding class-confusion matrices; Table S2 reports class-specific recall and loss gaps.'
 if p.text.startswith('Before submission:'): p.text='Revision v0.3 binds Table 1, Figures 1–3 and Tables S2–S3 to saved predictions and result records through the accompanying display package. No generation or fitting occurred. Outstanding submission work is full-methods literature inspection, author information, journal-specific formatting, and final data/code availability. Earlier gate dispositions remain unchanged.'
# Caption the existing Results table, preserving its position and values.
t=doc.tables[0]; p=doc.add_paragraph('Table 1. Primary held-out predictor performance',style='Caption');t._element.addprevious(p._p)
# Finish existing manuscript, then append one display per page for review/submission export.
for title,cap,name in captions:
 doc.add_page_break();doc.add_heading(title,level=1)
 run=doc.add_paragraph().add_run();run.add_picture(str(OUT/(name+'.png')),width=Inches(6.65))
 doc.add_paragraph(cap)
 doc.add_paragraph('Source: recovery_fit_20261010_014028_075555; saved predictions, row keys and RESULT.json. Full input hashes and exact plotted values are in the display package.',style='Caption')

def table(headers,data):
 t=doc.add_table(rows=1,cols=len(headers));t.style='Light Shading Accent 1'
 for cell,txt in zip(t.rows[0].cells,headers):cell.text=txt
 repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
 for row in data:
  for cell,txt in zip(t.add_row().cells,row):cell.text=str(txt)
 for row in t.rows:
  for cell in row.cells:
   for p in cell.paragraphs:
    for run in p.runs:run.font.size=Pt(9)
 return t
doc.add_page_break();doc.add_heading('Table S2. Primary class-specific recovery',level=1)
table(['Class','Joint recall (%)','Benchmark recall (%)','Mean loss gap','Gap share (%)'],[[m,f'{jr*100:.2f}',f'{br*100:.2f}',f'{gap:.5f}',f'{share*100:.2f}'] for mode,m,jr,br,gap,con,share in classrows if mode=='heterogeneous'])
doc.add_paragraph('Each class contributes 2,560 datasets. Mean loss gap is joint minus benchmark natural-log loss within that class. Dividing each class mean gap by seven gives its contribution to the total gap; dividing that contribution by the total gap gives the reported share. Shares sum to 100% before rounding. These are descriptive comparisons of fitted predictors, not causal mechanism contributions.')
doc.add_heading('Table S3. Mode-specific predictive performance',level=1)
selected=['standard','best_single','repeated','joint','benchmark']
table(['Predictor','Primary loss','Primary accuracy (%)','Sensitivity loss','Sensitivity accuracy (%)'],[[labels[names.index(n)],f'{h["predictors"][n]["loss"]:.6f}',f'{h["predictors"][n]["accuracy"]*100:.2f}',f'{analysis["homogeneous"]["predictors"][n]["loss"]:.6f}',f'{analysis["homogeneous"]["predictors"][n]["accuracy"]*100:.2f}'] for n in selected])
doc.add_paragraph('Primary is heterogeneous; sensitivity is homogeneous. Each mode contains 17,920 datasets and is evaluated separately. Best-single-family predictions use training-only family selection. Accuracy is descriptive; the gate uses log loss and its declared comparisons. Table 1 retains its original selection of reported accuracies. No sensitivity result substitutes for the primary gate.')
doc.add_paragraph('Source binding: predictor_performance.csv, class_comparison.csv and DISPLAY_DATA.json contain unrounded values. INPUT_IDENTITY.json records SHA-256 hashes of saved source files; EVIDENCE_SHA256.json covers the complete display package. The build script reproduces the displays without importing a simulator or estimator.',style='Caption')
dest=ROOT/'figure_output/BiSPM_Manuscript_Draft_v0_3.docx';doc.save(dest)
shutil.copyfile(dest,OUT/dest.name)
save('INPUT_IDENTITY.json',{'source_run':'recovery_fit_20261010_014028_075555','files_sha256':{str(p.relative_to(SRC)):sha(p) for p in [SRC/'source/RECOVERY_COMPLETE.json',SRC/'source/F1.json',SRC/'frozen/config.json',*(SRC/'source').glob('*/predictions.npz'),*(SRC/'source').glob('*/ROW_KEYS.json'),*(SRC/'source').glob('*/RESULT.json')]},'environment':{'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__},'scope':'read-only saved-output displays; no simulation or fitting'})
print(dest)
