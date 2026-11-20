/* Sample datasets for trying Guided mode without your own data (generated deterministically in the browser). */
(function (root) {
  "use strict";
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  const normal = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

  /** Customer churn: an ID column (auto-excluded), a signup date (time-based split), numeric + categorical
   *  features, and optionally a leaky column the leak detector should catch. */
  function churn({rows = 2000, leaky = false, seed = 7} = {}) {
    const r = rng(seed), plans = ["basic", "plus", "pro"], regions = ["north", "south", "east", "west"];
    const head = ["customer_id", "signup_date", "tenure_months", "monthly_spend", "support_calls", "plan", "region", "autopay"];
    if (leaky) head.push("refund_issued");
    head.push("churned");
    const lines = [head.join(",")];
    const start = Date.UTC(2022, 0, 1);
    for (let i = 0; i < rows; i++) {
      const tenure = Math.max(1, Math.round(36 * r() ** 1.3)), plan = plans[Math.floor(r() * 3)], region = regions[Math.floor(r() * 4)];
      const spend = Math.max(5, 20 + 25 * plans.indexOf(plan) + 8 * normal(r)), calls = Math.floor(-Math.log(1 - r()) * (plan === "basic" ? 2.2 : 1.2));
      const autopay = r() < 0.55;
      const z = -1.1 - 0.07 * tenure + 0.55 * calls + 0.012 * (spend - 45) + (autopay ? -0.8 : 0.3) + (plan === "basic" ? 0.5 : 0) + 0.7 * normal(r);
      const churned = r() < 1 / (1 + Math.exp(-z)) ? "yes" : "no";
      const date = new Date(start + Math.floor((i / rows) * 700 + r() * 30) * 864e5).toISOString().slice(0, 10);
      const row = [`C${String(100000 + i)}`, date, tenure, spend.toFixed(2), r() < 0.03 ? "" : calls, plan, region, autopay];
      if (leaky) row.push(churned === "yes" ? (r() < 0.98 ? "true" : "false") : (r() < 0.01 ? "true" : "false"));
      row.push(churned);
      lines.push(row.join(","));
    }
    return lines.join("\n") + "\n";
  }

  /** House prices (regression). */
  function houses({rows = 1500, seed = 3} = {}) {
    const r = rng(seed), hoods = ["riverside", "old_town", "hills", "suburb"], prem = [40, 25, 60, 0];
    const lines = ["sqft,bedrooms,age_years,neighborhood,has_garage,distance_km,price_k"];
    for (let i = 0; i < rows; i++) {
      const sqft = Math.round(600 + 2400 * r()), bed = Math.max(1, Math.round(sqft / 700 + normal(r) * 0.6)), age = Math.round(60 * r());
      const h = Math.floor(r() * 4), garage = r() < 0.6, dist = +(1 + 25 * r()).toFixed(1);
      const price = 50 + 0.16 * sqft + 12 * bed - 0.9 * age + prem[h] + (garage ? 18 : 0) - 2.2 * dist + 0.00002 * sqft * sqft * (h === 2 ? 1 : 0.3) + 18 * normal(r);
      lines.push([sqft, bed, age, hoods[h], garage, dist, price.toFixed(1)].join(","));
    }
    return lines.join("\n") + "\n";
  }

  root.NFSamples = {
    list: [
      {id: "churn", name: "Customer churn (2,000 rows, binary)", target: "churned", make: () => churn()},
      {id: "churn_leaky", name: "Churn with a leaky column (see the leak detector)", target: "churned", make: () => churn({leaky: true})},
      {id: "houses", name: "House prices (1,500 rows, regression)", target: "price_k", make: () => houses()},
    ],
  };
  if (typeof module !== "undefined" && module.exports) module.exports = root.NFSamples;
})(typeof globalThis !== "undefined" ? globalThis : this);
