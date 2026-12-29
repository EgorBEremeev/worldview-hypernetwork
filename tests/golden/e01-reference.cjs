const model = require('../../products/web-demo/src/model.js');
const fixture = require('./e01.json');

const {pair, higher_order: order, kapitza} = fixture;
const doubling = model.doublingEffect(order.n, order.k);
const rates = {};
const intervals = {};
for (const [unit, point] of Object.entries(fixture.units)) {
  const samples = point.samples.map(([t, N, J]) => ({t, N, J}));
  const result = model.integrateClock(samples, point.kstar);
  rates[unit] = [result.theta, result.personYears, result.initialRate, result.finalRate];
  intervals[unit] = result.intervals.map(value => [value.from, value.to, value.increment, value.cumulative]);
}
const data = {
  pair: [model.pairIntensity(pair.n, pair.q), model.clockRate(pair.n, pair.j, pair.kstar)],
  societies: fixture.societies.map(({n, eta, q, kstar}) => {
    const result = model.twoSocieties(n, eta, q, kstar);
    return [
      result.localJ, result.crossJ, result.totalJ, result.localRate, result.combinedRate,
      result.rateRatio, result.epochDurationRatio, result.asymptoticRateRatio, result.asymptoticDurationRatio,
    ];
  }),
  heterogeneity: fixture.heterogeneity.map(({masses, gamma}) => {
    const {H, multiplier} = model.heterogeneityMultiplier(masses, gamma);
    return [H, multiplier];
  }),
  higher_order: [
    model.combinations(order.n, order.k).toString(),
    model.orderClockRate(order.n, order.k),
    doubling.exact, doubling.asymptotic,
  ],
  jsd: fixture.jsd.map(({left, right}) => model.jsDivergence(left, right)),
  zeros: fixture.zero_and_unknown.slice(0, 2).map(({n, q, j}) => [
    model.pairIntensity(n, q), model.clockRate(n, j),
  ]),
  units: rates,
  intervals,
  kapitza: [
    model.kapitzaPopulation(kapitza.t1, kapitza.a, kapitza.tc),
    model.kapitzaPopulation(kapitza.t2, kapitza.a, kapitza.tc),
    model.kapitzaLives(kapitza.t1, kapitza.t2, kapitza.a, kapitza.tc, kapitza.lifetime),
  ],
};
console.log(JSON.stringify(data));
