import {move} from './jepa.mjs?v=2350c1e0-r2'
self.onmessage=async ({data})=>{
 try{postMessage(await move(data))}
 catch(e){console.error(e);postMessage({error:String(e.message||e).slice(0,120)})}
}
