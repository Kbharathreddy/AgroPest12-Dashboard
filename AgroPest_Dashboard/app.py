import streamlit as st
from core import *
import plotly.express as px
import plotly.graph_objects as go
import html
st.set_page_config(page_title='AgroPest-12 | Edge Intelligence',page_icon='🌿',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.stApp {background: radial-gradient(ellipse at 85% 0%,#183b44 0%,transparent 40%),linear-gradient(130deg,#0b1728,#15253c 65%,#112d34);}
[data-testid="stSidebar"] {background:linear-gradient(175deg,#10273b,#0c1727);border-right:1px solid #2b4455;}
.block-container {padding-top:2rem;max-width:1500px;}
.hero {background:linear-gradient(115deg,#163b43,#22566a 55%,#243e69);padding:30px 34px;border:1px solid #477482;border-radius:22px;margin-bottom:24px;box-shadow:0 12px 40px #0003;}
.hero h1 {font-size:clamp(1.8rem,3.4vw,3.2rem);line-height:1.12;margin:10px 0;color:#f4fffb;letter-spacing:-1px;}
.hero p {color:#d1e8ed;max-width:900px;margin:12px 0 0;font-size:1.02rem;}
.eyebrow {font-size:.72rem;letter-spacing:2.4px;color:#8ef0d1;font-weight:700;text-transform:uppercase;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#203b4e,#192a40);border:1px solid #375365;border-radius:15px;padding:16px;min-height:112px;}
[data-testid="stMetricValue"] {color:#9ff1d9;font-weight:650;}
[data-testid="stDataFrame"] {border:1px solid #31465b;border-radius:12px;}
h2,h3 {letter-spacing:-.4px;} .note {color:#a9c1d4;font-size:.9rem;}
[data-testid="stAlert"] {background:#192a40 !important;color:#d1e0ec !important;border:1px solid #31465b;border-radius:10px;}
</style>''',unsafe_allow_html=True)
C={n:c for n,c in zip(MODELS,COLORS)}
def hero(kicker,title,sub):
 st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(kicker)}</div><h1>{html.escape(title)}</h1><p>{html.escape(sub)}</p></div>',unsafe_allow_html=True)
def chart(fig,height=390):
 fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(12,27,42,.5)',font=dict(color='#eaf3fa',size=13),height=height,margin=dict(l=20,r=20,t=42,b=35),legend=dict(orientation='h',y=-.22),colorway=COLORS,hoverlabel=dict(bgcolor='#162c40'))
 fig.update_xaxes(gridcolor='#294055');fig.update_yaxes(gridcolor='#294055');st.plotly_chart(fig,use_container_width=True)
def kpis(items):
 for col,(label,value,helptext) in zip(st.columns(len(items)),items):col.metric(label,value,help=helptext)
def table(df,fmt=None):
 st.dataframe(df if fmt is None else df.style.format(fmt,na_rep='—'),hide_index=True,use_container_width=True)
def dl(df,name):st.download_button('Download table · CSV',df.to_csv(index=False).encode(),name,mime='text/csv')
rows=[]
for n,m in METRICS.items():
 rows.append({'Model':n,'Precision':m['precision']*100,'Recall':m['recall']*100,'F1':m['f1_score']*100,'mAP50':m['mAP50']*100,'mAP50–95':m['mAP50_95']*100,'Parameters (M)':m['parameters_millions'],'Reported GFLOPs':m['GFLOPs_unfused'],'ONNX MB':m['onnx_size_MB'],'Reported weight MB':m['model_size_MB'],'Training min':m['training_duration_minutes'],'TP':m['TP'],'FP':m['FP'],'FN':m['FN']})
DF=pd.DataFrame(rows).set_index('Model').loc[MODELS].reset_index()
CPU=readj(J/'benchmarks/CPU_summary.json');GPU=readj(J/'benchmarks/GPU_summary.json');PAR=readj(J/'evidence/final_prediction_consistency.json')
with st.sidebar:
 st.markdown('### 🌿 AGROPEST / 12')
 st.caption('EDGE INTELLIGENCE · RESEARCH DEMONSTRATION')
 page=st.radio('Dashboard sections',['01 · Executive overview','02 · Dataset & methodology','03 · Model comparison','04 · Image comparison lab','05 · Training & evaluation gallery','06 · Jetson performance','07 · Live ONNX inference','08 · Research evidence'])
 st.divider();st.markdown('**Research team**');st.write('Bharath · YOLOv10n\n\nRitu · YOLO11n\n\nUdhaya · RT-DETR-R18');st.caption('Evidence snapshot · 30 Nov 2026');st.caption('Recorded evidence is separate from live inference.')
if page.startswith('01'):
 hero('Edge-based smart agriculture monitoring system','AgroPest-12 | From detection to edge intelligence','Three trained detection architectures, one agricultural monitoring problem, and a measured deployment on NVIDIA Jetson AGX Orin.')
 kpis([('Model architectures','3','Independent training pipelines'),('Test images','546','689 annotated boxes'),('Highest COCO mAP50–95','50.29%','RT-DETR-R18'),('Selected edge GPU FPS',f"{GPU['fps']:.2f}",'YOLO11n, final Jetson benchmark')])
 st.subheader('Research question')
 st.write('How can lightweight object detection balance agricultural organism recognition, computational requirements and offline edge deployment?')
 a,b,c=st.columns(3)
 for col,n,owner in zip([a,b,c],MODELS,OWNERS):
  with col:
   st.markdown(f'#### {n}');st.caption(owner);st.metric('COCO mAP50–95',f"{METRICS[n]['mAP50_95']:.2%}");st.write({'YOLOv10n':'Highest precision at the fixed confidence threshold; compact NMS-free export.','YOLO11n':'Highest fixed-threshold F1; selected and deployed on Jetson.','RT-DETR-R18':'Highest AP and recall; larger transformer-based detector.'}[n])
 st.subheader('Accuracy versus model complexity')
 fig=px.scatter(DF,x='Parameters (M)',y='mAP50–95',size='ONNX MB',color='Model',color_discrete_map=C,hover_data=['F1','Precision','Recall'],text='Model');fig.update_traces(textposition='top center');fig.update_yaxes(title='COCO mAP50–95 (%)',range=[35,57]);chart(fig,430)
 st.subheader('System workflow');st.markdown('**Dataset audit → Independent training → COCO test evaluation → Model selection → Jetson deployment → Offline detection & telemetry**')
 st.caption('YOLO11n is the deployed model. RT-DETR-R18 leads on AP, while YOLO11n provides the highest observed F1 at confidence 0.25 and the fewest parameters. Only YOLO11n has measured Jetson results; no three-model hardware-speed ranking is claimed.')
elif page.startswith('02'):
 hero('Data & experimental design','A common agricultural test set','12 organism categories · original training data retained · frozen validation/test protocol.')
 kpis([('Train','11,502','Original training split'),('Validation','1,095','Images'),('Test','546','Images'),('All annotations','17,312','Original split totals')])
 d=pd.read_csv(DATA/'models/YOLOv10n/dataset/class_distribution.csv');chart(px.bar(d,x='Class name',y=['Train boxes','Val boxes','Test boxes'],barmode='stack',title='Bounding boxes by class and split'));table(d);dl(d,'class_distribution.csv')
 st.subheader('Protocol');table(pd.DataFrame([['Input','640 × 640; YOLO letterbox, RT-DETR direct resize'],['Training','20 epochs; batch 16; seed 42; Tesla T4 reported'],['AP','COCO 101-point, IoU 0.50–0.95, min confidence 0.001, top 100'],['P/R/F1','Micro; confidence 0.25, class-aware one-to-one IoU ≥ 0.50'],['Postprocess','YOLO11n class-aware NMS 0.70; YOLOv10n & RT-DETR NMS-free'],['Optimizers','YOLOv10n SGD; YOLO11n AdamW (auto); RT-DETR AdamW, separate head/backbone LR']],columns=['Setting','Definition']))
 st.caption('Training split: 11,502 original images (two identified train–test duplicate pairs retained). Corrected protocol: 11,500 images.')
 st.subheader('Dataset integrity');st.metric('Verified benchmark images','40 / 40');checks=readj(DATA/'manifest_checks.json');table(pd.DataFrame([{'Model':n,'Test image count (546)': 'Verified' if x.get('images') == 546 else 'Not assessed','Annotation count (689)': 'Verified' if x.get('annotations') == 689 else 'Not assessed'} for n,x in checks.items()]));st.caption('Counts confirmed from recorded evaluations. All 40 benchmark source images are SHA-256 verified. Full-test image hashes and annotation coordinates were independently matched for YOLOv10n and RT-DETR-R18; YOLO11n full-test files were not supplied.')
elif page.startswith('03'):
 hero('Comparative results','Accuracy, trade-offs & class performance','Same reported COCO definitions; compare model pipelines rather than architecture alone.')
 kpis([('Best precision','76.04%','YOLOv10n'),('Best recall','83.31%','RT-DETR-R18'),('Best F1','73.17%','YOLO11n'),('Best AP50','81.05%','RT-DETR-R18')])
 metrics=['Precision','Recall','F1','mAP50','mAP50–95'];long=DF.melt(id_vars='Model',value_vars=metrics,var_name='Metric',value_name='Percent');fig=px.bar(long,x='Metric',y='Percent',color='Model',barmode='group',color_discrete_map=C,text_auto='.1f');fig.update_yaxes(range=[0,100]);chart(fig,430)
 table(DF, {c:'{:.4f}' for c in DF.columns if c not in ['Model','TP','FP','FN']});dl(DF,'three_model_comparison.csv')
 st.caption('RT-DETR weight MB is FP16-equivalent (actual FP32 weights 80.55 MB). GFLOPs use different conventions; RT-DETR count excludes some operations. Training durations are reported, not controlled timings.')
 col1,col2=st.columns(2)
 with col1:chart(px.bar(DF.melt(id_vars='Model',value_vars=['TP','FP','FN'],var_name='Count type',value_name='Count'),x='Count type',y='Count',color='Model',barmode='group',color_discrete_map=C,title='Detection counts at confidence 0.25'))
 with col2:chart(px.bar(DF,x='Model',y='ONNX MB',color='Model',color_discrete_map=C,title='Actual ONNX file size',text_auto='.2f'))
 st.subheader('Class-level analysis');metric=st.selectbox('Class metric',['AP50','AP50-95','Precision','Recall','F1-score']);cl=pd.DataFrame({n:class_table(n).set_index('Class name')[metric]*100 for n in MODELS});fig=go.Figure(go.Heatmap(z=cl.values,x=cl.columns,y=cl.index,colorscale=[[0,'#25344b'],[.5,'#287e8b'],[1,'#b0f4ce']],zmin=0,zmax=100,text=np.round(cl.values,1),texttemplate='%{text:.1f}%',colorbar=dict(title='%')));fig.update_yaxes(autorange='reversed');chart(fig,570);table(cl.reset_index(),{n:'{:.2f}%' for n in MODELS})
elif page.startswith('04'):
 hero('Interactive evidence lab','One image. Three detectors.','40 original frozen benchmark images · saved detections · ground truth · no GPU required.')
 cat=st.selectbox('Filter by annotated class',['All classes']+list(CLASSES.values()));opts=[n for n in BENCH_PATHS if cat=='All classes' or any(CLASSES[a['category_id']]==cat for a in GT[n])];name=st.selectbox('Benchmark image',opts,format_func=lambda n:n.split('.rf.')[0]);conf=st.slider('Filter saved confidence',.25,.95,.25,.01);st.caption('Lower bound is 0.25 because the saved YOLO11n Jetson detections were collected at that threshold. Higher thresholds only filter saved detections; NMS is not rerun.')
 im=Image.open(BENCH_PATHS[name]).convert('RGB');ground=GT[name];panels=[('Ground truth',draw(im,ground,'#a8f0c3'))];results=[]
 for n,color in zip(MODELS,COLORS):
  preds=[p for p in PRED[n][name] if p['score']>=conf];r=match(ground,preds);results.append({'Model':n,'Detections':len(preds),**r});panels.append((f"{n} | TP {r['TP']} FP {r['FP']} FN {r['FN']}",draw(im,preds,color)))
 wide=st.toggle('Four panels in one row',value=False)
 for start in range(0,4,4 if wide else 2):
  for col,(title,img) in zip(st.columns(4 if wide else 2),panels[start:start+(4 if wide else 2)]):col.markdown('**'+title+'**');col.image(img,use_container_width=True)
 r=pd.DataFrame(results);table(r,{x:'{:.2%}' for x in ['Precision','Recall','F1']});st.download_button('Download this comparison image',composite(panels),file_name='comparison.png',mime='image/png');dl(r,'image_metrics.csv')
 st.caption('YOLOv10n and RT-DETR: saved full-test predictions. YOLO11n: actual final Jetson GPU detections on the same original images. These are mixed-backend examples, not a new controlled full-test evaluation. For identical CPU ONNX runtime across all models, use Live ONNX inference.')
elif page.startswith('05'):
 hero('Training evidence','Convergence & diagnostic graphs','Explore epoch-level results, saved confusion matrices, precision–recall curves and detection successes/failures.')
 f=go.Figure()
 for n in MODELS:
  h=history(n);col='val_mAP50_95' if n=='RT-DETR-R18' else 'metrics/mAP50-95(B)';f.add_scatter(x=list(range(1,len(h)+1)),y=h[col]*100,name=n,mode='lines+markers',line=dict(color=C[n]))
 f.update_layout(title='Recorded validation mAP50–95 by epoch',xaxis_title='Epoch',yaxis_title='mAP (%)');chart(f,410);st.caption('YOLO curves use native validation AP; RT-DETR uses COCO validation AP. Loss definitions and checkpoint selection also differ.')
 n=st.radio('Model',MODELS,horizontal=True);base=DATA/'models'/n;h=history(n);loss=[x for x in h.columns if x.startswith(('train/','val/','train_loss','val_loss'))];chosen=st.multiselect('Loss series (within-model only)',loss,default=loss[:min(3,len(loss))]);
 if chosen:
  fig=go.Figure();
  for x in chosen:fig.add_scatter(x=list(range(1,len(h)+1)),y=h[x],name=x,mode='lines+markers')
  fig.update_layout(xaxis_title='Epoch',yaxis_title='Recorded loss');chart(fig)
 typ=st.radio('Gallery',['Evaluation graphs','Sample detections'],horizontal=True)
 folders=([base/'graphs',base/'notebook_graphs'] if typ=='Evaluation graphs' else [base/'sample_predictions',base/'notebook_comparisons']);files=[p for folder in folders if folder.exists() for p in sorted(folder.iterdir()) if p.suffix.lower() in ['.png','.jpg']];chosen_file=st.selectbox('Evidence file',files,format_func=lambda p:f'{p.parent.name} / {p.name}');st.image(str(chosen_file),use_container_width=True);st.download_button('Download original evidence image',chosen_file.read_bytes(),chosen_file.name)
elif page.startswith('06'):
 hero('Measured deployment · NVIDIA Jetson AGX Orin','Real edge performance','Selected YOLO11n · corrected final benchmark · CPU ONNX Runtime vs GPU NVIDIA PyTorch CUDA.')
 kpis([('GPU latency',f"{GPU['average_latency_ms']:.2f} ms",'Pipeline excluding disk I/O'),('GPU throughput',f"{GPU['fps']:.2f} FPS",'Reciprocal mean latency'),('Speedup',f"{CPU['average_latency_ms']/GPU['average_latency_ms']:.2f}×",'CPU vs GPU deployment configurations'),('Latency reduction',f"{(1-GPU['average_latency_ms']/CPU['average_latency_ms'])*100:.2f}%",'Corrected final results')])
 comp=pd.read_csv(J/'benchmarks/Final_CPU_GPU_Comparison.csv');table(comp);dl(comp,'jetson_final_comparison.csv')
 a,b=st.columns(2)
 with a:chart(px.bar(pd.DataFrame({'Backend':['CPU ORT','GPU CUDA'],'Latency ms':[CPU['average_latency_ms'],GPU['average_latency_ms']]}),x='Backend',y='Latency ms',color='Backend',color_discrete_sequence=[COLORS[2],COLORS[0]],text_auto='.2f',title='Mean latency'))
 with b:chart(px.bar(pd.DataFrame({'Backend':['CPU ORT','GPU CUDA'],'FPS':[CPU['fps'],GPU['fps']]}),x='Backend',y='FPS',color='Backend',color_discrete_sequence=[COLORS[2],COLORS[0]],text_auto='.2f',title='Throughput'))
 raw=pd.concat([pd.read_csv(J/'benchmarks'/f'{d}_raw_results.csv') for d in ['CPU','GPU']],ignore_index=True);chart(px.box(raw,x='device',y='latency_ms',color='device',color_discrete_sequence=[COLORS[2],COLORS[0]],points='outliers',title='Latency distribution · 120 measurements per backend'))
 st.subheader('Prediction consistency');kpis([('Matched boxes',f"{PAR['matched_boxes']}/{PAR['cpu_boxes']}",'Same image/class and IoU ≥ .5'),('Mean box IoU',f"{PAR['mean_matched_box_iou']:.6f}",'Not detection accuracy'),('Mean confidence gap',f"{PAR['mean_confidence_difference']:.6f}",'Absolute difference')]);st.caption('40 images × 3 repeats per configuration, batch 1, FP32, 10 warmups, same OpenCV NMS; latency includes preprocessing/inference/postprocessing, excludes disk I/O.')
 st.subheader('Sustained GPU telemetry');tel=pd.read_csv(J/'evidence/sustained_gpu_telemetry.csv');work=readj(J/'evidence/telemetry_workload.json');kpis([('Sustained FPS',f"{work['fps']:.2f}",'Separate telemetry run'),('Predictions',str(work['images_processed']),'Separate workload'),('Duration',f"{work['duration_seconds']:.2f} s",'500 ms samples')]);key=st.selectbox('Telemetry signal',['gpu_utilization_percent','system_ram_mb','gpu_temperature_c','cpu_temperature_c']);chart(px.line(tel,x='elapsed_seconds',y=key,title=key.replace('_',' ').title(),markers=True));table(pd.read_csv(J/'evidence/telemetry_summary.csv'))
 st.subheader('Offline operation');st.code((J/'evidence/offline_demonstration.log').read_text(),language='text');f=st.selectbox('Jetson detection example',sorted((J/'outputs/all_gpu_predictions').glob('*.jpg')),format_func=lambda p:p.name);st.image(str(f),width=520)
 st.caption('CPU and GPU use different runtime configurations. Telemetry is from a separate sustained workload.')
elif page.startswith('07'):
 hero('Optional live inference','Run the three exported ONNX models','Use the same uploaded image or any built-in benchmark image. This CPU demonstration is not the recorded Jetson benchmark.')
 source=st.radio('Image source',['Built-in benchmark','Upload image','Local full test dataset'],horizontal=True);known=None;im=None
 if source=='Built-in benchmark':
  known=st.selectbox('Image',list(BENCH_PATHS),format_func=lambda n:n.split('.rf.')[0]);im=Image.open(BENCH_PATHS[known]).convert('RGB')
 elif source=='Upload image':
  f=st.file_uploader('Choose original image',type=['jpg','jpeg','png','webp']);
  if f:
   b=f.getvalue();im=Image.open(io.BytesIO(b)).convert('RGB');digest=hashlib.sha256(b).hexdigest();known=next((n for n,h in HASHES.items() if h==digest),None)
 else:
  root=st.text_input('Local test/images folder (546 originals)');known=st.selectbox('Frozen test image',list(HASHES));p=Path(root)/known
  if root and p.is_file():
   if hashlib.sha256(p.read_bytes()).hexdigest()==HASHES[known]:im=Image.open(p).convert('RGB')
   else:st.write('Image hash differs from frozen manifest.')
  elif root:st.caption('File not found. Provide the actual test/images path.')
 selected=st.multiselect('Models',MODELS,default=MODELS);conf=st.slider('Confidence',.05,.95,.25,.01)
 @st.cache_resource(show_spinner=False)
 def sess(n):
  import onnxruntime as ort
  opt=ort.SessionOptions();opt.intra_op_num_threads=2;return ort.InferenceSession(str(onnx_path(n)),sess_options=opt,providers=['CPUExecutionProvider'])
 if im is not None:
  st.image(im,width=300,caption='Original input')
  if st.button('Run selected models',type='primary',disabled=not selected):
   panels=[('Ground truth' if known else 'Original (no ground truth)',draw(im,GT[known],'#a8f0c3') if known else im)];results=[]
   for n in selected:
    try:
     with st.spinner(f'Running {n} on CPU…'):p=infer(n,im,sess(n),conf)
     panels.append((n,draw(im,p,C[n])));results.append({'Model':n,'Detections':len(p),**(match(GT[known],p) if known else {})})
    except Exception as e:st.write(f'{n}: {e}')
   st.session_state['live_result']=(panels,results)
  if 'live_result' in st.session_state:
   panels,results=st.session_state['live_result'];st.caption('Last completed inference run; click Run again after changing image or threshold.')
   for start in range(0,len(panels),2):
    for col,(title,img) in zip(st.columns(2),panels[start:start+2]):col.markdown('**'+title+'**');col.image(img,use_container_width=True)
   if results:table(pd.DataFrame(results));st.download_button('Download last result',composite(panels),'live_comparison.png','image/png')
 st.caption('Reference ONNX CPU inference; not independently established as equivalent to full-test predictions. RT-DETR export has reported numerical differences and requires stronger box parity validation. Unknown uploaded images have no ground truth and no accuracy metrics.')
else:
 hero('Reproducibility','Evidence and methodology','A transparent record of what was measured, what was verified, and what remains outside the experiment.')
 st.markdown('#### Evidence checks');st.json(readj(DATA/'provenance.json'));st.markdown('#### Export verification');table(pd.DataFrame([['YOLOv10n','12','1×300×6','40/40 local images; 47/47 boxes matched, min IoU 0.99999905'],['YOLO11n','12','1×16×8400','50/50 counts/classes reported; Jetson CPU/GPU 46/46 box agreement'],['RT-DETR-R18','16','logits 1×300×12; boxes 1×300×4','20/20 count agreement; max raw logit diff 1.64, max raw box diff 0.591; not strong numeric parity']],columns=['Model','ONNX opset','Output','Evidence']))
 st.markdown('#### Experimental scope')
 st.write('• Original training split retained two identified leakage pairs.\n\n• Different optimizers, losses, augmentations, resize and postprocessing mean the study compares model pipelines, not isolated architecture effects.\n\n• YOLO11n full-test raw predictions and manifest were not included; its metrics are extracted from executed notebook output (AP rounded).\n\n• GFLOPs and timing conventions differ. RT-DETR weight size is FP16-equivalent, not its actual FP32 checkpoint size.\n\n• Only YOLO11n was deployed on Jetson. No TensorRT, measured power/energy or cloud comparison.\n\n• Saved image comparison is mixed-backend. Live CPU ONNX inference is a separate demonstration.')
 with st.expander('Original experiment protocol'):st.code((J/'evidence/EXPERIMENT_PROTOCOL.txt').read_text(),language='text')
 with st.expander('Shared dataset protocol'):st.markdown((S/'SHARED_EVALUATION_PROTOCOL.md').read_text())
 with st.expander('Hardware/software configuration'):st.code((J/'evidence/hardware_software_configuration.txt').read_text(),language='text')
