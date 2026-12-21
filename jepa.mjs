// Snake JEPA attention v1. RGB tile atlas + little-endian float32 inference tensors.
const dirs=['up','right','down','left'], F=Float32Array
const sigmoid=x=>1/(1+Math.exp(-x)), silu=x=>x*sigmoid(x)
let pending
async function load(){
  const res=await fetch(new URL('./jepa.bin',import.meta.url))
  if(!res.ok) throw Error('JEPA weights HTTP '+res.status)
  const data=await res.arrayBuffer()
  if(data.byteLength!==719240) throw Error('Invalid JEPA file')
  if(globalThis.crypto?.subtle){
    const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',data))
    if(Array.from(digest,x=>x.toString(16).padStart(2,'0')).join('')!=='72f112c114dd45b02d311d81dc1499d50c011e8c994a7c175032bd4da45d9062') throw Error('JEPA checksum')
  }
  let offset=7104
  const take=n=>{const a=new F(data,offset,n);offset+=4*n;return a}
  const layer=(n,m,b=true)=>[take(n*m),b?take(m):new F(m)]
  return {tiles:new Uint8Array(data,0,7104),c1:layer(192,24),c2:layer(384,48),c3:layer(432,48),
    query:layer(576,192,false),keys:layer(64,292),s1:layer(7,32),s2:layer(32,16),s3:layer(16,1,false),
    loc:layer(48,5),scale:take(96),bias:take(96),mean:take(96),variance:take(96),b1:layer(96,32),b2:layer(32,1)}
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
function linear(x,[w,b],activation=false){
  const out=new F(b.length)
  for(let i=0;i<b.length;i++){
    let sum=b[i],base=i*x.length
    for(let j=0;j<x.length;j++) sum+=x[j]*w[base+j]
    out[i]=activation?silu(sum):sum
  }
  return out
}
// Input HWC, kernels OHWI. The patch buffer includes zero padding.
function conv(x,size,channels,k,stride,pad,layer){
  const n=size/stride,out=new F(n*n*layer[1].length),patch=new F(k*k*channels)
  for(let y=0;y<n;y++) for(let a=0;a<n;a++){
    patch.fill(0)
    const left=a*stride-pad,start=Math.max(0,left),end=Math.min(size,left+k)
    for(let j=0;j<k;j++){
      const row=y*stride-pad+j
      if(row<0||row>=size)continue
      patch.set(x.subarray((row*size+start)*channels,(row*size+end)*channels),(j*k+start-left)*channels)
    }
    out.set(linear(patch,layer,true),(y*n+a)*layer[1].length)
  }
  return out
}
function softmax(x){
  const m=Math.max(...x),v=x.map(a=>Math.exp(a-m)),s=v.reduce((a,b)=>a+b,0)
  return v.map(a=>a/s)
}
function scores(rgb,w){
  const shallow=conv(F.from(rgb,x=>x/255),96,3,8,4,2,w.c1)
  const latent=conv(conv(shallow,24,24,4,2,1,w.c2),12,48,3,1,1,w.c3)
  const pose=new F(576),food=new F(144),body=new F(144),block=new F(96)
  let density=0
  for(let i=0;i<144;i++){
    const loc=linear(latent.subarray(i*48,i*48+48),w.loc)
    for(let j=0;j<4;j++)pose[j*144+i]=2*loc[j]
    food[i]=2*loc[4]
    const origin=(i/12|0)*48+(i%12)*2
    for(let j=0;j<96;j++){
      const pixel=origin+((j>>1)&1)*24+(j&1)
      block[j]=(shallow[pixel*24+(j>>2)]-w.mean[j])*w.scale[j]/Math.sqrt(w.variance[j]+1e-5)+w.bias[j]
    }
    body[i]=sigmoid(linear(linear(block,w.b1,true),w.b2)[0])
    density+=body[i]
  }
  const q=linear(softmax(pose),w.query),f=softmax(food)
  return [0,1,2].map(i=>{
    const k=linear(q.subarray(i*64,i*64+64),w.keys)
    let target=0,occupied=0
    for(let j=0;j<144;j++){
      target+=sigmoid(k[j])*f[j]
      occupied=Math.max(occupied,sigmoid(k[144+j])*body[j])
    }
    const features=new F([...softmax(k.subarray(288)),target,occupied,density/144])
    return linear(linear(linear(features,w.s1,true),w.s2,true),w.s3)[0]
  })
}
export async function move(state){
  const w=await (pending??=load().catch(e=>{pending=undefined;throw e}))
  const logits=scores(render(state,w.tiles),w)
  if(!logits.every(Number.isFinite))throw Error('JEPA inference failed')
  const turn=logits.indexOf(Math.max(...logits))-1
  return {action:dirs[(dirs.indexOf(state.direction)+turn+4)%4]}
}
