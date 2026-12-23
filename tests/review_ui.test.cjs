const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
class Element{
  constructor(tag='div'){this.tag=tag;this.children=[];this.dataset={};this.className='';this.hidden=false;this._value='';this.checked=false;this.readyState=1;this.currentTime=0;this.paused=true;const classes=new Set();this.classList={add:x=>classes.add(x),remove:x=>classes.delete(x),contains:x=>classes.has(x)};}
  scrollIntoView(){this.scrolled=true} pause(){this.paused=true} play(){this.paused=false;return Promise.resolve()}
  append(...nodes){this.children.push(...nodes)}
  add(option){this.children.push(option);if(!this._value)this._value=option.value}
  replaceChildren(...nodes){this.children=nodes;this._value=''}
  get value(){return this._value} set value(value){this._value=this.tag==='select'&&!this.children.some(option=>option.value===String(value))?'':String(value)}
  addEventListener(type,callback){this.events??={};this.events[type]=callback}
  setAttribute(){} focus(){}
  querySelectorAll(selector){
    const match=node=>selector.startsWith('.')?node.className===selector.slice(1):
      selector==='[data-speaker][data-field]'?node.dataset?.speaker&&node.dataset?.field:
      selector==='[data-denoise-speaker]'?node.dataset?.denoiseSpeaker!==undefined:
      selector==='[data-segment-index]'?node.dataset?.segmentIndex!==undefined:
      selector==='[data-sample-index]:checked'?node.dataset?.sampleIndex!==undefined&&node.checked:false;
    const found=[];function visit(node){if(match(node))found.push(node);(node.children||[]).forEach(visit)}
    this.children.forEach(visit);return found;
  }
}
const nodes=new Map(),document={querySelector(id){if(!nodes.has(id))nodes.set(id,new Element());return nodes.get(id)},createElement:tag=>new Element(tag),createTextNode:text=>({textContent:text})};
const item={transcript:[{start:0,end:3,text:'first',speaker:'SPEAKER_02',raw_indices:[0]},{start:4,end:7,text:'second',speaker:'SPEAKER_02',raw_indices:[1]}],id:'current',name:'test.wav',decisions:{},manual_speakers:{},speakers:[{speaker:'SPEAKER_02',samples:[{index:0,start:0,end:3,text:'first'},{index:1,start:4,end:7,text:'second'}]}]};
let posted;
const context=vm.createContext({document,console,Date,Option:function(text,value){this.text=text;this.value=value},fetch:async(url,options)=>{
  if(url==='/api/review/save'){posted=JSON.parse(options.body);item.manual_speakers=posted.manual_speakers;item.decisions=posted.decisions;item.speakers[0].samples.forEach(sample=>sample.assignment=posted.segment_assignments[sample.index]);item.transcript.forEach((entry,i)=>{entry.assignment=posted.segment_assignments[i];const edit=posted.paragraph_edits?.[i];if(edit){entry.text=edit.text;entry.speech_mode=edit.speech_mode}entry.speaker_name=entry.speech_mode==='overlap'?'多人重叠':entry.speech_mode==='skip'?'说话人待定':posted.manual_speakers[entry.assignment]||entry.speaker});return{ok:true,json:async()=>({saved:true})}}
  return{ok:true,json:async()=>url==='/api/review/items'?{items:[item]}:{voiceprints:[]}};
}});
const script=fs.readFileSync(require('node:path').join(__dirname,'../web/review.html'),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
vm.runInContext(script,context);
(async()=>{
  await new Promise(setImmediate);
  assert.match(nodes.get('#player').src,/timeline=recognition/);const host=nodes.get('#speakers'),assignments=host.querySelectorAll('.sample-assignment');
  assert.equal(assignments[0].value,'SPEAKER_02');assert.equal(assignments[1].value,'SPEAKER_02');assert.equal(vm.runInContext('rows.length',context),2);document.querySelector('#followPlayback').checked=true;nodes.get('#player').currentTime=4.5;nodes.get('#player').ontimeupdate();assert.equal(vm.runInContext('currentIndex',context),1);assert.equal(vm.runInContext('rows[1].scrolled',context),true);await vm.runInContext('seekEntry(0,false)',context);assert.equal(nodes.get('#player').currentTime,0);assert.equal(posted,undefined);assert(assignments[0].children.some(option=>option.text==='登记为新声纹'));
  const audio=nodes.get('#player');audio.seeking=true;const pendingSeek=vm.runInContext('seekEntry(1,true)',context);assert.equal(audio.paused,true);assert.equal(audio.currentTime,4);audio.seeking=false;audio.events.seeked();await pendingSeek;assert.equal(audio.paused,false);
  assignments[0].value='__new__';assignments[0].onchange();
  const key=assignments[0].value,names=host.querySelectorAll('.sample-name');
  assert(key.startsWith('manual_'));assert.equal(names[0].hidden,false);
  await nodes.get('#save').onclick();
  assert.equal(posted,undefined);assert.match(nodes.get('#status').textContent,/填写/);
  names[0].value='Alice';names[0].oninput();assert.equal(posted,undefined);names[0].onchange();
  assert(assignments[1].children.some(option=>option.text==='Alice'&&option.value===key));
  assignments[1].value=key;assignments[1].onchange();
  await nodes.get('#save').onclick();
  assert.equal(posted.manual_speakers[key],'Alice');
  assert.deepEqual(posted.decisions[key].sample_indices,[0,1]);
  assert.equal(posted.segment_assignments['1'],key);
  const reloaded=host.querySelectorAll('.sample-assignment');
  assert.equal(reloaded[0].value,key);assert.match(host.querySelectorAll('.transcript-meta')[0].textContent,/Alice/);assert.match(nodes.get('#currentParagraph').textContent,/Alice/);assert.equal(host.querySelectorAll('.sample-name')[0].value,'Alice');
  const previous=posted,editors=host.querySelectorAll('.transcript-edit'),modes=host.querySelectorAll('.speech-mode');
  editors[0].value='人工修正 [听不清]';editors[0].oninput();modes[0].value='overlap';modes[0].onchange();modes[1].value='skip';modes[1].onchange();
  assert.equal(posted,previous);assert.equal(host.querySelectorAll('.sample-check')[0].children[0].disabled,true);assert.equal(host.querySelectorAll('.sample-check')[0].children[0].checked,false);
  await nodes.get('#save').onclick();
  assert.equal(posted.paragraph_edits['0'].text,'人工修正 [听不清]');assert.equal(posted.segment_assignments['0'],'overlap');assert.equal(posted.segment_assignments['1'],'unassigned');
  assert.match(host.querySelectorAll('.transcript-meta')[0].textContent,/多人重叠/);assert.match(host.querySelectorAll('.transcript-meta')[1].textContent,/说话人待定/);assert.equal(host.querySelectorAll('.transcript-edit')[0].value,'人工修正 [听不清]');
  console.log('PASS: chronological review, precise playback, save-only text editing, overlap/skip exclusion, names and edited content restored after save');
})().catch(error=>{console.error(error);process.exitCode=1});
