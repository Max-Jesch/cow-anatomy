// Decoder for cow_light. No dependencies.
// const parts = await loadCow('cow_light.json', 'cow_light.bin.gz');  each part: {id, sys, en, la, de, mirror, position:Float32Array, index:Uint16Array, uv?:Float32Array (muscles: metres along / across the fibres), tendon?:Uint8Array (0 meat, 225 tendon, 240 cut face)}
async function gunzip(buf){return new Uint8Array(await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())}
function decodeCow(meta,B){
  const u16=(o,n,k)=>B[o+k]|B[o+n+k]<<8, zz=x=>(x>>>1)^-(x&1);
  return meta.parts.map(m=>{
    const n=m.n,N3=n*3,position=new Float32Array(N3);
    for(let a=0;a<3;a++){let v=0;for(let i=0;i<n;i++){v+=zz(u16(m.p,N3,a*n+i));position[i*3+a]=m.lo[a]+v*m.sc[a]}}
    const T=m.t*3,index=new Uint16Array(T);let hi=0;for(let i=0;i<T;i++){const x=hi-u16(m.i,T,i);index[i]=x;if(x>=hi)hi=x+1}
    const out={...m,position,index};
    if(m.u!==undefined){const U=new Float32Array(n*2),K=new Uint8Array(n);let k=0;
      for(let a=0;a<2;a++){let v=0;for(let i=0;i<n;i++){v+=zz(u16(m.u,n*2,a*n+i));U[i*2+a]=v/2000}}
      for(let i=0;i<n;i++){k=(k+B[m.k+i])&255;K[i]=k*15}out.uv=U;out.tendon=K}
    return out})}
async function loadCow(json,bin){const [m,b]=await Promise.all([fetch(json).then(r=>r.json()),fetch(bin).then(r=>r.arrayBuffer())]);return decodeCow(m,await gunzip(b))}
