/* Dependency-free mathematical model; usable in a browser and in Node.js. */
(function (root, factory) {
  'use strict';
  const model = factory();
  if (typeof module === 'object' && module.exports) module.exports = model;
  else root.HypernetworkModel = model;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const finite = (value, name) => {
    if (typeof value !== 'number' || !Number.isFinite(value)) throw new RangeError(`${name}: ожидается конечное число`);
    return value;
  };
  const nonnegative = (value, name) => {
    finite(value, name);
    if (value < 0) throw new RangeError(`${name}: значение не может быть отрицательным`);
    return value;
  };
  const positive = (value, name) => {
    finite(value, name);
    if (value <= 0) throw new RangeError(`${name}: значение должно быть положительным`);
    return value;
  };
  const population = (value, name = 'N') => {
    if (!Number.isSafeInteger(value) || value < 1) throw new RangeError(`${name}: ожидается положительное целое число`);
    return value;
  };

  /** Exact number of k-element subsets; returns BigInt, never a rounded count. */
  function combinations(n, k) {
    population(n);
    if (!Number.isSafeInteger(k) || k < 0 || k > 10000) throw new RangeError('k: ожидается целое число от 0 до 10 000');
    if (k > n) return 0n;
    const m = Math.min(k, n-k), bn = BigInt(n);
    let result = 1n;
    for (let i=1; i<=m; i++) result = result * (bn-BigInt(i)+1n) / BigInt(i);
    return result;
  }

  /** q: effective interaction frequency per potential pair per unit time. */
  function pairIntensity(n, q = 1) {
    population(n); nonnegative(q, 'q');
    return q * n * (n-1) / 2;
  }

  /** Participant-normalized intrinsic clock rate, for pair interactions. */
  function clockRate(n, J, Kstar = 1) {
    positive(n, 'N'); nonnegative(J, 'J'); positive(Kstar, 'K*');
    return 2 * J / (Kstar * n);
  }

  /** Two disjoint communities. Cross-pair frequency is eta * q. */
  function twoSocieties(n, eta, q = 1, Kstar = 1) {
    population(n); nonnegative(eta, 'η');
    if (n < 2) throw new RangeError('N: для сравнения нужно не менее двух участников');
    if (eta > 1) throw new RangeError('η: допустим диапазон от 0 до 1');
    positive(q, 'q'); positive(Kstar, 'K*');
    if (!Number.isSafeInteger(2*n)) throw new RangeError('2N превышает безопасный целочисленный диапазон');
    const localJ = pairIntensity(n, q), crossJ = eta * q * n * n;
    const totalJ = 2 * localJ + crossJ;
    const localRate = clockRate(n, localJ, Kstar);
    const combinedRate = clockRate(2*n, totalJ, Kstar);
    const rateRatio = combinedRate / localRate;
    return { localJ, crossJ, totalJ, localRate, combinedRate, rateRatio,
      epochDurationRatio: 1 / rateRatio,
      asymptoticRateRatio: 1 + eta,
      asymptoticDurationRatio: 1 / (1 + eta) };
  }

  /** k-way intensity with constant accessible frequency q per combination. */
  function orderClockRate(n, k, q = 1, Kstar = 1) {
    population(n); nonnegative(q, 'q'); positive(Kstar, 'K*');
    if (!Number.isSafeInteger(k) || k < 1 || k > 20) throw new RangeError('k: допустим диапазон 1–20');
    // Participant normalization: k * I_k / N; equivalent to q*C(N-1,k-1).
    return q * Number(n > 1 ? combinations(n-1, k-1) : (k === 1 ? 1n : 0n)) / Kstar;
  }

  function doublingEffect(n, k) {
    population(n);
    if (!Number.isSafeInteger(k) || k < 1 || k > 20) throw new RangeError('k: допустим диапазон 1–20');
    if (!Number.isSafeInteger(n*2)) throw new RangeError('2N превышает безопасный диапазон');
    if (n < k) throw new RangeError('N должно быть не меньше k');
    const rate = orderClockRate(n, k), doubled = orderClockRate(2*n, k);
    return { exact: doubled/rate, asymptotic: 2**(k-1) };
  }

  /** Normalize nonnegative frequencies or shares. */
  function normalize(values) {
    if (!Array.isArray(values) || !values.length) throw new TypeError('Ожидается непустой массив');
    values.forEach((v, i) => nonnegative(v, `Значение ${i+1}`));
    // Scaling prevents overflow when adding very large frequencies.
    const maximum = values.reduce((a,b) => Math.max(a,b),0);
    if (maximum === 0) throw new RangeError('Сумма значений должна быть положительной');
    const scaled = values.map(v => v/maximum);
    const sum = scaled.reduce((a,b)=>a+b,0);
    return scaled.map(v => v/sum);
  }

  /** H is the probability that two independent draws differ by category. */
  function heterogeneity(values) {
    const p = normalize(values);
    return Math.max(0, Math.min(1, 1-p.reduce((sum,v)=>sum+v*v,0)));
  }
  function heterogeneityMultiplier(values, gamma) {
    nonnegative(gamma, 'γ');
    const H = heterogeneity(values);
    return { H, multiplier: (1-H) + gamma*H };
  }

  /** Jensen–Shannon divergence, log base 2, range [0,1]. */
  function jsDivergence(a, b) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) throw new RangeError('Спектры должны иметь одинаковое число категорий');
    const p=normalize(a), q=normalize(b);
    let result=0;
    for(let i=0;i<p.length;i++) {
      const m=(p[i]+q[i])/2;
      if(p[i]>0) result+=0.5*p[i]*Math.log2(p[i]/m);
      if(q[i]>0) result+=0.5*q[i]*Math.log2(q[i]/m);
    }
    return Math.max(0, Math.min(1,result));
  }

  /** Trapezoidal integration of an observed/imputed time series [{t,N,J}]. */
  function integrateClock(samples, Kstar = 1) {
    positive(Kstar, 'K*');
    if(!Array.isArray(samples) || samples.length<2) throw new RangeError('Необходимо минимум два наблюдения');
    const data=samples.map((p,i)=>{
      if (!p || typeof p !== 'object') throw new TypeError(`Строка ${i+1}: неверный формат`);
      finite(p.t, `Время ${i+1}`); positive(p.N, `N ${i+1}`); nonnegative(p.J, `J ${i+1}`);
      return { t:p.t,N:p.N,J:p.J, rate:clockRate(p.N,p.J,Kstar) };
    });
    let theta=0, personYears=0;
    const intervals=[];
    for (let i=1;i<data.length;i++) {
      const prev=data[i-1], curr=data[i], dt=curr.t-prev.t;
      if (dt<=0) throw new RangeError('Время должно строго возрастать');
      const increment=0.5*(prev.rate+curr.rate)*dt;
      theta+=increment; personYears+=0.5*(prev.N+curr.N)*dt;
      intervals.push({ from:prev.t,to:curr.t,increment,cumulative:theta });
    }
    return { theta,personYears,intervals,initialRate:data[0].rate,finalRate:data.at(-1).rate };
  }

  /** Kapitza hyperbolic phase; not a model beyond its domain. */
  function kapitzaPopulation(t, A, Tc) {
    finite(t, 't'); positive(A, 'A'); finite(Tc, 'Tc');
    if(t>=Tc) throw new RangeError('Гиперболическая формула применима только при t < Tc');
    return A/(Tc-t);
  }
  function kapitzaLives(t1, t2, A, Tc, lifetime) {
    finite(t1, 't1'); finite(t2, 't2'); positive(lifetime, 'L');
    if(t2<=t1) throw new RangeError('t2 должно быть больше t1');
    const n1=kapitzaPopulation(t1,A,Tc), n2=kapitzaPopulation(t2,A,Tc);
    return A/lifetime*Math.log(n2/n1);
  }

  return Object.freeze({ combinations,pairIntensity,clockRate,twoSocieties,orderClockRate,doublingEffect,normalize,heterogeneity,heterogeneityMultiplier,jsDivergence,integrateClock,kapitzaPopulation,kapitzaLives });
});
