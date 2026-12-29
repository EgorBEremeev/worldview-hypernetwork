const test = require('node:test');
const assert = require('node:assert/strict');
const M = require('../src/model.js');
const close = (actual,expected,tol=1e-10)=>assert.ok(Math.abs(actual-expected)<=tol*Math.max(1,Math.abs(expected)),`${actual} != ${expected}`);
test('exact combinations including counts exceeding JS safe integers',()=>{
  assert.equal(M.combinations(10,2),45n);
  assert.equal(M.combinations(10,3),120n);
  assert.equal(M.combinations(10,0),1n);
  assert.equal(M.combinations(3,4),0n);
  assert.equal(M.combinations(1000000000,2),499999999500000000n);
});
test('two populations: isolation vs complete integration',()=>{
  close(M.twoSocieties(1000,0).rateRatio,1);
  const joined=M.twoSocieties(1000,1);
  close(joined.totalJ,M.pairIntensity(2000));
  close(joined.rateRatio,1+1000/999);
  close(joined.epochDurationRatio,1/joined.rateRatio);
  close(joined.asymptoticRateRatio,2);
});
test('50% connectivity: exact vs asymptotic',()=>{
  const r=M.twoSocieties(1000,0.5);
  close(r.rateRatio,1+500/999);
  close(r.asymptoticRateRatio,1.5);
  close(r.asymptoticDurationRatio,2/3);
});
test('higher-order doubling tends to 2^(k-1)',()=>{
  close(M.orderClockRate(4,3),3);
  assert.ok(Math.abs(M.doublingEffect(1000000,2).exact-2)<0.00001);
  assert.ok(Math.abs(M.doublingEffect(1000000,3).exact-4)<0.00002);
  assert.ok(Math.abs(M.doublingEffect(1000000,4).exact-8)<0.00004);
});
test('H and gamma preserve normalization and nonnegative baseline',()=>{
  close(M.heterogeneity([1,1]),0.5);
  close(M.heterogeneity([25,25,25,25]),0.75);
  close(M.heterogeneity([10,0,0]),0);
  close(M.heterogeneityMultiplier([1,1,1,1],2).multiplier,1.75);
  close(M.heterogeneityMultiplier([1,1,1,1],1).multiplier,1);
  close(M.heterogeneityMultiplier([1,1],0).multiplier,0.5);
});
test('JSD is symmetric, bounded and handles zero mass',()=>{
  close(M.jsDivergence([2,3],[20,30]),0);
  close(M.jsDivergence([1,0],[0,1]),1);
  close(M.jsDivergence([1,0,0],[0,1,0]),1);
  close(M.jsDivergence([5,3,2],[2,3,5]),M.jsDivergence([2,3,5],[5,3,2]));
});
test('clock integration closes to Kapitza linear population law for constant q',()=>{
  const r=M.integrateClock([{t:0,N:1000,J:499500},{t:100,N:2000,J:1999000},{t:200,N:3000,J:4498500}],1000000);
  close(r.theta,0.3998);
  close(r.personYears,400000);
  close(r.initialRate,0.000999);
  close(r.finalRate,0.002999);
});
test('Kapitza lives per natural-log epoch A/L',()=>{
  const A=186e9,Tc=100,L=20,t1=0,t2=Tc-(Tc-t1)/Math.E;
  close(M.kapitzaPopulation(t2,A,Tc)/M.kapitzaPopulation(t1,A,Tc),Math.E);
  close(M.kapitzaLives(t1,t2,A,Tc,L),9.3e9);
});
test('reject invalid counts, frequencies, distributions and unordered time',()=>{
  assert.throws(()=>M.twoSocieties(1,0.5),RangeError);
  assert.throws(()=>M.twoSocieties(100,1.1),RangeError);
  assert.throws(()=>M.pairIntensity(5,-1),RangeError);
  assert.throws(()=>M.heterogeneity([0,0]),RangeError);
  assert.throws(()=>M.jsDivergence([1,2],[1]),RangeError);
  assert.throws(()=>M.integrateClock([{t:0,N:2,J:1},{t:0,N:3,J:2}]),RangeError);
  assert.throws(()=>M.kapitzaPopulation(100,186e9,100),RangeError);
});
