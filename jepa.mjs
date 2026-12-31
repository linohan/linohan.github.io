import * as ort from './ort.wasm.min.mjs'
ort.env.wasm.numThreads=1
const dirs=['up','right','down','left']
let pending
async function load(){
 const phase=phase=>self.postMessage({phase})
 let bytes=0
 phase('下载模型与引擎 · 约 25 MB')
 const [tiles,model,wasm]=await Promise.all(['tiles.bin','2350c1e0.onnx','ort-wasm-simd-threaded.wasm'].map(async (name,i)=>{
  const path=new URL(name,import.meta.url)
  let r
  try{r=await fetch(path,{cache:location.search.includes('retry')?'reload':'default'})}
  catch{throw Error(name+' 网络连接失败')}
  if(!r.ok)throw Error(name+' HTTP '+r.status)
  const size=[7104,14433556,11210254][i]
  const buf=new Uint8Array(size)
  let n=0
  if(r.body&&r.body.getReader){
   const reader=r.body.getReader()
   for(;;){
    const {done,value}=await reader.read()
    if(done)break
    if(n+value.length>size)throw Error(name+' 文件异常')
    buf.set(value,n);n+=value.length
    const prev=bytes>>20
    bytes+=value.length
    if((bytes>>20)!==prev)phase('下载中 '+(bytes>>20)+' / 25 MB')
   }
  }else{const b=await r.arrayBuffer();n=b.byteLength;if(n===size)buf.set(new Uint8Array(b))}
  if(n!==size)throw Error(name+' 文件不完整')
  return buf
 }))
 phase('初始化 h-JEPA 引擎')
 ort.env.wasm.wasmBinary=wasm.buffer
 const session=await ort.InferenceSession.create(model,{executionProviders:['wasm']})
 phase('计算第一步')
 return {tiles,session}
}
function render({width,height,snake,food,direction},tiles){
  const d=dirs.indexOf(direction),grid=new Uint8Array(144),seen=new Set()
  const fail=()=>{throw RangeError('Expected a valid 12x12 snake state')}
  if(width!==12||height!==12||d<0||!Array.isArray(snake)||!snake.length||snake.length>=144) fail()
  function index(p){
    if(!Array.isArray(p)||p.length!==2||!p.every(x=>Number.isInteger(x)&&x>=0&&x<12)) fail()
    const i=p[0]+12*p[1]
    if(seen.has(i)) fail()
    seen.add(i)
    return i
  }
  grid[index(food)]=16
  const cells=snake.map(index)
  for(let i=1;i<cells.length;i++){
    const a=cells[i-1],b=cells[i],k=[-12,1,12,-1].indexOf(a-b)
    if(k<0||Math.abs(a%12-b%12)>1||(i===1&&k!==d)) fail()
    grid[b]=1<<k
    if(i>1) grid[a]=21+4*Math.log2(grid[a])+(k^2)
  }
  grid[cells[0]]=17+d
  const rgb=new Uint8Array(96*96*3)
  for(let i=0;i<144;i++) for(let y=0;y<8;y++){
    const start=192*grid[i]+24*y
    rgb.set(tiles.subarray(start,start+24),((i/12|0)*8+y)*288+i%12*24)
  }
  return rgb
}
export async function move(state){
  const w=await (pending||(pending=load().catch(e=>{pending=undefined;throw e})))
  const rgb=render(state,w.tiles),x=new Float32Array(rgb.length)
  for(let i=0;i<9216;i++)for(let j=0;j<3;j++)x[i+9216*j]=rgb[3*i+j]/255
  const result=await w.session.run({rgb:new ort.Tensor('float32',x,[1,3,96,96])})
  const logits=result[w.session.outputNames[0]].data
  if(!logits.every(Number.isFinite))throw Error('JEPA inference failed')
  const turn=logits.indexOf(Math.max(...logits))-1
  return {action:dirs[(dirs.indexOf(state.direction)+turn+4)%4]}
}
