(function(root){
  'use strict';
  const headIndices=(heads,maxDim,dim)=>{
    if(![heads,maxDim,dim].every(Number.isInteger)||heads<1||dim<1||dim>maxDim) throw new RangeError('Invalid head dimensions');
    return Array.from({length:heads},(_,h)=>Array.from({length:dim},(_,c)=>h*maxDim+c)).flat();
  };
  const deltaCells=(a,b,A,B)=>{
    if(a<0||b<0||A<a||B<b) throw new RangeError('Widths must grow');
    return (A-a)*b+A*(B-b);
  };
  const steps=(from,to)=>Array.from({length:Math.abs(to-from)},(_,i)=>from+(i+1)*Math.sign(to-from));
  const energySaving=(energy,baseline)=>100*(1-energy/baseline);
  const blockFlops=(batch,tokens,width)=>24*batch*tokens*width**2+4*batch*tokens**2*width;
  const api={headIndices,deltaCells,steps,energySaving,blockFlops};
  if(typeof module!=='undefined') module.exports=api;
  else root.ShardMath=api;
})(typeof globalThis!=='undefined'?globalThis:this);
