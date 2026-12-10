import { useEffect, useState } from 'react'
import axios from 'axios'
import './ml-insights.css'
import { Activity, AlertTriangle, Database, LoaderCircle, RefreshCw, ShieldCheck } from 'lucide-react'
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, BarChart, Bar } from 'recharts'

const api = axios.create({ baseURL: import.meta.env.VITE_API_URL || 'http://localhost:8000/api' })

export default function InsightsUpgrade() {
  const [meta, setMeta] = useState(null)
  const [importance, setImportance] = useState([])
  const [tree, setTree] = useState(null)
  const [publicData, setPublicData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  async function load() {
    const [m, f, t, d] = await Promise.all([api.get('/model/info'), api.get('/analytics/feature-importance'), api.get('/model/tree'), api.get('/datasets')])
    setMeta(m.data); setImportance(f.data); setTree(t.data); const pub=d.data.datasets.find(x => x.id === 'uci-credit-approval'); setPublicData({...pub, benchmark:pub?.model})
  }
  useEffect(() => { load().catch(() => setMessage('Could not load the model report. Check the backend status.')) }, [])
  async function train(datasetId) {
    setBusy(true); setMessage('')
    try {
      const response = await api.post('/model/train', { dataset_id: datasetId, activate: datasetId === 'synthetic' })
      if (datasetId === 'uci-credit-approval') setPublicData({ ...publicData, benchmark: response.data })
      else await load()
      setMessage(datasetId === 'synthetic' ? 'Tuned loan model saved and activated.' : 'Public credit benchmark trained and saved separately. The loan model remains active.')
    } catch (e) { setMessage(e.response?.data?.detail || 'Training failed.') }
    finally { setBusy(false) }
  }
  const m = meta?.metrics
  const roc = (m?.roc_curve?.fpr || []).map((x, i) => ({ fpr: x, tpr: m.roc_curve.tpr[i] }))
  const pr = (m?.precision_recall_curve?.recall || []).map((x, i) => ({ recall: x, precision: m.precision_recall_curve.precision[i] }))
  return <>
    <div className="page-title"><div><div className="eyebrow">MODEL TRANSPARENCY</div><h1>Model insights</h1><p>Cross-validated tuning, holdout evaluation, and the active tree’s decision structure.</p></div><button className="secondary-btn" disabled={busy} onClick={() => train('synthetic')}>{busy ? <LoaderCircle className="spin" size={16}/> : <RefreshCw size={16}/>} Tune & retrain loan model</button></div>
    {message && <div className="notice glass"><Activity size={17}/><span>{message}</span></div>}
    <div className="notice glass"><AlertTriangle size={17}/><span>Metrics use a stratified held-out split and stratified 5-fold CV. They remain specific to the selected historical dataset; they do not establish real-world lending validity or fairness.</span></div>
    <section className="stats-grid insight-stats">{[['ACCURACY',m?.accuracy],['PRECISION',m?.precision],['RECALL',m?.recall],['F1 SCORE',m?.f1],['ROC-AUC',m?.roc_auc]].map(([k,v],i)=><div className="stat glass" key={k}><div className="stat-top"><span>{k}</span><i className={['blue','green','violet','rose','blue'][i]}>{i===0?<ShieldCheck size={15}/>:<Activity size={15}/>}</i></div><strong>{v==null?'—':`${(v*100).toFixed(1)}%`}</strong><small>{i===4?'positive class probability':'stratified test split'}</small></div>)}</section>
    <div className="dash-grid insights-grid">
      <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">GENERALIZATION</div><h2>Train versus test</h2></div></div>{m?.training_vs_testing&&<><div className="metric-bars">{[['Accuracy',m.training_vs_testing.train_accuracy,m.training_vs_testing.test_accuracy],['Macro F1',m.training_vs_testing.train_f1_macro,m.training_vs_testing.test_f1_macro]].map(([label,a,b])=><div className="metric-row" key={label}><span>{label}</span><div className="track"><i style={{width:`${a*100}%`}}/></div><b>{(b*100).toFixed(1)}%</b></div>)}</div><p className="chart-caption">Train to test gaps: accuracy {(m.training_vs_testing.accuracy_gap*100).toFixed(1)} pp · macro F1 {(m.training_vs_testing.f1_macro_gap*100).toFixed(1)} pp. Large positive gaps can indicate overfitting.</p></>}</div>
      <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">STRATIFIED 5-FOLD CV</div><h2>Macro F1 by fold</h2></div></div><div className="fold-row">{m?.cross_validation?.folds?.map((v,i)=><div key={i}><span>Fold {i+1}</span><b>{(v*100).toFixed(1)}%</b></div>)}</div><p className="chart-caption">Grid search refit criterion: macro F1 · CV mean {(m?.cross_validation?.best_mean*100).toFixed(1)}% ± {(m?.cross_validation?.best_std*100).toFixed(1)} pp.</p></div>
    </div>
    <div className="dash-grid insights-grid">
      <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">THRESHOLD PERFORMANCE</div><h2>ROC curve</h2></div></div><ResponsiveContainer width="100%" height={220}><LineChart data={roc}><CartesianGrid stroke="#e8edf5"/><XAxis dataKey="fpr" type="number" domain={[0,1]} tick={{fontSize:9}} label={{value:'False positive rate',position:'insideBottom',offset:-4,fontSize:9}}/><YAxis dataKey="tpr" type="number" domain={[0,1]} tick={{fontSize:9}} label={{value:'True positive rate',angle:-90,position:'insideLeft',fontSize:9}}/><Tooltip/><Line dataKey="tpr" stroke="#5575d5" dot={false} strokeWidth={2}/></LineChart></ResponsiveContainer></div>
      <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">THRESHOLD PERFORMANCE</div><h2>Precision–recall curve</h2></div></div><ResponsiveContainer width="100%" height={220}><LineChart data={pr}><CartesianGrid stroke="#e8edf5"/><XAxis dataKey="recall" type="number" domain={[0,1]} tick={{fontSize:9}} label={{value:'Recall',position:'insideBottom',offset:-4,fontSize:9}}/><YAxis dataKey="precision" type="number" domain={[0,1]} tick={{fontSize:9}} label={{value:'Precision',angle:-90,position:'insideLeft',fontSize:9}}/><Tooltip/><Line dataKey="precision" stroke="#5b9a7a" dot={false} strokeWidth={2}/></LineChart></ResponsiveContainer></div>
    </div>
    <div className="dash-grid insights-grid">
      <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">FEATURE CONTRIBUTION</div><h2>Feature importance</h2></div></div><ResponsiveContainer width="100%" height={250}><BarChart data={importance.slice(0,9)} layout="vertical" margin={{left:5,right:15}}><CartesianGrid horizontal={false} stroke="#e8edf5"/><XAxis type="number" hide/><YAxis dataKey="feature" type="category" width={140} tick={{fontSize:10,fill:'#65758c'}} axisLine={false} tickLine={false}/><Tooltip formatter={x=>Number(x).toFixed(3)}/><Bar dataKey="importance" fill="#5275de" radius={[0,5,5,0]} barSize={15}/></BarChart></ResponsiveContainer><p className="chart-caption">Impurity-based importance is model reliance, not causal effect or a fairness measure.</p></div>
      <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">HOLDOUT</div><h2>Confusion matrix</h2></div></div>{m?.confusion_matrix&&<div className="matrix-wrap"><div className="matrix-label">Predicted →</div><div className="matrix"><div className="matrix-head"></div>{m.confusion_labels.map(x=><div className="matrix-head" key={x}>{x}</div>)}{m.confusion_matrix.map((row,i)=><><div className="matrix-side" key={`l${i}`}>{m.confusion_labels[i]}</div>{row.map((v,j)=><div className="matrix-cell" key={`${i}-${j}`}>{v}</div>)}</>)}</div><small>Rows are actual class; columns are predicted class.</small></div>}</div>
    </div>
    <div className="dash-grid insights-grid">
      <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">CLASS DISTRIBUTION</div><h2>Split composition</h2></div></div><div className="detail-list">{Object.entries(m?.class_distribution||{}).map(([split,counts])=><div key={split}><span>{split}</span><b>{Object.entries(counts).map(([label,count])=>`${label}: ${count}`).join(' / ')}</b></div>)}</div></div>
      <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">PER-CLASS EVALUATION</div><h2>Classification report</h2></div></div><div className="table-wrap"><table><thead><tr><th>CLASS</th><th>PRECISION</th><th>RECALL</th><th>F1</th><th>SUPPORT</th></tr></thead><tbody>{Object.entries(m?.classification_report||{}).filter(([,r])=>r&&typeof r==='object'&&'f1-score'in r).map(([label,r])=><tr key={label}><td>{label}</td><td>{Number(r.precision).toFixed(3)}</td><td>{Number(r.recall).toFixed(3)}</td><td>{Number(r['f1-score']).toFixed(3)}</td><td>{r.support}</td></tr>)}</tbody></table></div></div>
    </div>
    <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">ACTUAL TREE</div><h2>Interactive decision tree</h2></div><span className="subtle-tag">depth {tree?.max_depth ?? '—'}</span></div><p className="chart-caption">Numeric thresholds are in original units; one-hot splits use 0.5 to test a category indicator. Leaves show predicted class and training-fold class counts.</p>{tree?.nodes&&<TreeNode id={0} nodes={tree.nodes} depth={0}/>}</div>
    <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">PUBLIC DATA REFERENCE</div><h2>UCI Credit Approval benchmark</h2></div><span className="subtle-tag">{publicData?.license || 'CC BY 4.0'}</span></div><p className="chart-caption">690 credit-card application records · 15 anonymized predictors · target +/−. This is not a loan dataset and cannot replace the loan-form model because the source does not define A1–A15 meanings.</p><a className="text-link" href="https://archive.ics.uci.edu/dataset/27/credit+approval" target="_blank" rel="noreferrer">UCI dataset, source schema & license ↗</a><button className="secondary-btn" disabled={busy} onClick={()=>train('uci-credit-approval')}>{busy?<LoaderCircle className="spin" size={16}/>:<Database size={16}/>} Train separate benchmark</button>{publicData?.benchmark&&<div className="success-box"><ShieldCheck size={17}/><div><b>Separate benchmark saved; loan model unchanged.</b><span>Macro F1 {(publicData.benchmark.search.best_cv_mean*100).toFixed(1)}% CV · test ROC-AUC {(publicData.benchmark.metrics.roc_auc*100).toFixed(1)}%</span></div></div>}</div>
    <div className="panel glass"><div className="panel-heading"><div><div className="eyebrow">BEST GRID CANDIDATE</div><h2>Training metadata</h2></div></div><div className="detail-list">{[['Dataset',meta?.dataset_source],['Rows',meta?.dataset_rows],['Search candidates',meta?.search?.candidates],['Best macro F1 CV',meta?.search?.best_cv_mean?.toFixed(4)],['Parameters',JSON.stringify(meta?.parameters)],['Model version',meta?.model_version]].map(([k,v])=><div key={k}><span>{k}</span><b>{v??'—'}</b></div>)}</div></div>
  </>
}

function TreeNode({id,nodes,depth}) {
  const n=nodes[id]; if(!n)return null
  const counts=Object.entries(n.class_counts||{}).map(([k,v])=>`${k}: ${v}`).join(' · ')
  if(n.leaf)return <div className="tree-leaf" style={{marginLeft:Math.min(depth*12,100)}}>Leaf #{n.id} · predicts <b>{n.prediction}</b> · {n.samples} samples ({counts})</div>
  return <details className="tree-node" open={depth<2} style={{marginLeft:Math.min(depth*12,100)}}><summary><b>{n.feature}</b> ≤ {Number(n.threshold).toPrecision(4)} <span>· node {n.id} · {n.samples} samples ({counts})</span></summary><div className="tree-branches"><div><small>True (left)</small><TreeNode id={n.left} nodes={nodes} depth={depth+1}/></div><div><small>False (right)</small><TreeNode id={n.right} nodes={nodes} depth={depth+1}/></div></div></details>
}
