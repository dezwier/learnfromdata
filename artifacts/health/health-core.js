// Health export -> daily series. Runs in the page's worker and in build_demo.mjs (Node 22),
// so the demo and an uploaded export go through the same code.
//
// Reads Apple Health's export.zip without a library: the zip's central directory gives
// where apple_health_export/export.xml starts, and the browser's own DecompressionStream
// inflates it as a stream. The XML (often several GB) is never held whole: tags are cut
// out of each decoded chunk, the ones we chart are folded into per-day totals, the rest
// are skipped. Only the per-day result leaves this file.
(function (root) {
  "use strict";

  // ---------- zip ----------
  async function bytes(blob, start, end) {
    return new Uint8Array(await blob.slice(start, end).arrayBuffer());
  }
  const u16 = (b, i) => b[i] | (b[i + 1] << 8);
  const u32 = (b, i) => (b[i] | (b[i + 1] << 8) | (b[i + 2] << 16) | (b[i + 3] << 24)) >>> 0;
  const u64 = (b, i) => u32(b, i) + u32(b, i + 4) * 2 ** 32;

  // Finds export.xml in the zip: { start, size, method } of its compressed bytes.
  async function findExportXml(blob) {
    const tailLen = Math.min(blob.size, 65557 + 20);
    const tail = await bytes(blob, blob.size - tailLen, blob.size);
    let eocd = -1;
    for (let i = tail.length - 22; i >= 0; i--) {
      if (u32(tail, i) === 0x06054b50) { eocd = i; break; }
    }
    if (eocd < 0) throw new Error("This is not a zip file. Pick the export.zip the Health app made.");
    let cdCount = u16(tail, eocd + 10);
    let cdSize = u32(tail, eocd + 12);
    let cdOffset = u32(tail, eocd + 16);
    // Zip64: the real numbers sit in the zip64 end record.
    if (cdOffset === 0xffffffff || cdCount === 0xffff) {
      const loc = eocd - 20;
      if (loc >= 0 && u32(tail, loc) === 0x07064b50) {
        const recOff = u64(tail, loc + 8);
        const rec = await bytes(blob, recOff, recOff + 56);
        cdCount = u64(rec, 32);
        cdSize = u64(rec, 40);
        cdOffset = u64(rec, 48);
      }
    }
    const cd = await bytes(blob, cdOffset, cdOffset + cdSize);
    const dec = new TextDecoder();
    let p = 0;
    for (let n = 0; n < cdCount && p + 46 <= cd.length; n++) {
      if (u32(cd, p) !== 0x02014b50) break;
      const method = u16(cd, p + 10);
      let csize = u32(cd, p + 20);
      let usize = u32(cd, p + 24);
      const nameLen = u16(cd, p + 28), extraLen = u16(cd, p + 30), commentLen = u16(cd, p + 32);
      let local = u32(cd, p + 42);
      const name = dec.decode(cd.subarray(p + 46, p + 46 + nameLen));
      // zip64 extra field: values that are 0xffffffff above follow in this order.
      let e = p + 46 + nameLen;
      const eEnd = e + extraLen;
      while (e + 4 <= eEnd) {
        const id = u16(cd, e), len = u16(cd, e + 2);
        if (id === 0x0001) {
          let q = e + 4;
          if (usize === 0xffffffff) { usize = u64(cd, q); q += 8; }
          if (csize === 0xffffffff) { csize = u64(cd, q); q += 8; }
          if (local === 0xffffffff) { local = u64(cd, q); q += 8; }
        }
        e += 4 + len;
      }
      if (/(^|\/)export\.xml$/.test(name)) {
        const lh = await bytes(blob, local, local + 30);
        if (u32(lh, 0) !== 0x04034b50) throw new Error("The zip looks damaged.");
        const start = local + 30 + u16(lh, 26) + u16(lh, 28);
        return { start, size: csize, method, usize };
      }
      p += 46 + nameLen + extraLen + commentLen;
    }
    throw new Error("No export.xml in this zip. Pick the export.zip the Health app made.");
  }

  // ---------- dates ----------
  // "2022-02-01 00:03:21 +0100" -> epoch ms
  function ms(s) {
    const sign = s.charCodeAt(20) === 45 ? -1 : 1;
    return (
      Date.UTC(+s.slice(0, 4), +s.slice(5, 7) - 1, +s.slice(8, 10), +s.slice(11, 13), +s.slice(14, 16), +s.slice(17, 19)) -
      sign * (+s.slice(21, 23) * 60 + +s.slice(23, 25)) * 60000
    );
  }
  function addDays(day, n) {
    const d = new Date(Date.UTC(+day.slice(0, 4), +day.slice(5, 7) - 1, +day.slice(8, 10)) + n * 86400000);
    return d.toISOString().slice(0, 10);
  }
  // A night belongs to the day you wake up: anything ending after 18:00 counts for tomorrow.
  const nightOf = (date, clock) => (clock >= 18 * 60 ? addDays(date, 1) : date);

  // ---------- time zones ----------
  // The export writes every time in one fixed offset: the phone's when it exported, whatever
  // the season or wherever you were. The Watch keeps the real place on sleep records and
  // workouts (metadata HKTimeZone, such as Asia/Tokyo). Those give a timeline of where you were,
  // and every record is placed in its local day and clock time from that timeline.
  const fmts = new Map();
  function zoneFormat(tz) {
    if (!fmts.has(tz)) {
      let f = null;
      try {
        f = new Intl.DateTimeFormat("en-US", { timeZone: tz, hourCycle: "h23", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
      } catch (e) { /* unknown zone: fall back to the export's offset */ }
      fmts.set(tz, f);
    }
    return fmts.get(tz);
  }
  const offsets = new Map();
  // Minutes ahead of UTC in zone tz during the UTC hour holding t (null for an unknown zone).
  function zoneOffset(tz, t) {
    const h = Math.floor(t / 3600000);
    const k = tz + "|" + h;
    let o = offsets.get(k);
    if (o === undefined) {
      const f = zoneFormat(tz);
      if (!f) o = null;
      else {
        const p = {};
        for (const x of f.formatToParts(new Date(h * 3600000))) p[x.type] = x.value;
        o = Math.round((Date.UTC(+p.year, +p.month - 1, +p.day, +p.hour % 24, +p.minute) - h * 3600000) / 60000);
      }
      offsets.set(k, o);
    }
    return o;
  }
  // Local date and minutes since midnight for epoch ms t at an offset in minutes.
  function local(t, off) {
    const d = new Date(t + off * 60000);
    return { d: d.toISOString().slice(0, 10), c: d.getUTCHours() * 60 + d.getUTCMinutes() };
  }

  // ---------- record handling ----------
  // Sums per day, per source: the iPhone and the Watch both count steps, so per day we
  // keep the source with the most rather than adding them up.
  const SUM = {
    StepCount: "steps",
    DistanceWalkingRunning: "walk_km",
    DistanceCycling: "cycle_km",
    FlightsClimbed: "flights",
    AppleExerciseTime: "ex_rec",
    AppleStandTime: "stand_min",
    TimeInDaylight: "daylight_min",
    ActiveEnergyBurned: "active_rec",
    BasalEnergyBurned: "basal_kcal",
  };
  // Averages per day.
  const AVG = {
    HeartRateVariabilitySDNN: "hrv",
    RespiratoryRate: "resp",
    WalkingHeartRateAverage: "whr",
    RestingHeartRate: "rhr",
    VO2Max: "vo2",
    BodyMass: "weight",
  };
  const STAGE = {
    HKCategoryValueSleepAnalysisInBed: 0,
    HKCategoryValueSleepAnalysisAsleepUnspecified: 1,
    HKCategoryValueSleepAnalysisAsleep: 1,
    HKCategoryValueSleepAnalysisAsleepCore: 2,
    HKCategoryValueSleepAnalysisAsleepDeep: 3,
    HKCategoryValueSleepAnalysisAsleepREM: 4,
    HKCategoryValueSleepAnalysisAwake: 5,
  };

  function attr(tag, name) {
    const k = tag.indexOf(" " + name + '="');
    if (k < 0) return null;
    const s = k + name.length + 3;
    return tag.slice(s, tag.indexOf('"', s));
  }

  function toKm(v, unit) {
    if (unit === "km") return v;
    if (unit === "m") return v / 1000;
    if (unit === "mi") return v * 1.609344;
    if (unit === "ft") return v * 0.0003048;
    if (unit === "yd") return v * 0.0009144;
    return v;
  }
  function toKcal(v, unit) {
    if (unit === "kJ") return v / 4.184;
    return v; // kcal, Cal
  }

  function createAggregator() {
    const hours = new Map(); // UTC hour -> totals; days come once the time zones are known
    const rings = new Map(); // Activity rings, already per local day
    const nightVals = []; // [end ms, key, value] for per-night numbers
    const segs = []; // sleep records
    const workouts = [];
    const sources = new Map();
    const places = []; // [ms, time zone] from records that carry one
    let records = 0;
    let current = null; // the open <Workout>
    let target = null; // the open record that may get an HKTimeZone
    let exportOff = null; // the export's own offset, in minutes

    const hour = (t) => {
      const h = Math.floor(t / 3600000);
      let b = hours.get(h);
      if (!b) hours.set(h, (b = { sums: {}, avg: {} }));
      return b;
    };
    const addAvg = (d, key, v) => {
      const a = d.avg[key] || (d.avg[key] = [0, 0, Infinity, -Infinity]);
      a[0] += v; a[1]++;
      if (v < a[2]) a[2] = v;
      if (v > a[3]) a[3] = v;
    };

    function record(tag) {
      target = null;
      const t0 = tag.indexOf('type="');
      if (t0 < 0) return;
      const t1 = tag.indexOf('"', t0 + 6);
      const type = tag.slice(t0 + 30, t1); // after type="HKQuantityTypeIdentifier / HKCategoryTypeIdentifier
      const start = attr(tag, "startDate");
      if (!start) return;
      if (exportOff === null) exportOff = (start.charCodeAt(20) === 45 ? -1 : 1) * (+start.slice(21, 23) * 60 + +start.slice(23, 25));

      if (type === "HeartRate") {
        addAvg(hour(ms(start)), "hr", +attr(tag, "value"));
      } else if (type === "OxygenSaturation") {
        let v = +attr(tag, "value");
        if (v <= 1) v *= 100;
        addAvg(hour(ms(start)), "spo2", v);
      } else if (SUM[type]) {
        const src = attr(tag, "sourceName") || "";
        let v = +attr(tag, "value");
        const unit = attr(tag, "unit");
        if (type.startsWith("Distance")) v = toKm(v, unit);
        else if (type.endsWith("EnergyBurned")) v = toKcal(v, unit);
        const b = hour(ms(start));
        const per = b.sums[SUM[type]] || (b.sums[SUM[type]] = {});
        per[src] = (per[src] || 0) + v;
        sources.set(src, (sources.get(src) || 0) + 1);
      } else if (AVG[type]) {
        addAvg(hour(ms(start)), AVG[type], +attr(tag, "value"));
      } else if (type === "AppleSleepingWristTemperature") {
        let v = +attr(tag, "value");
        if (attr(tag, "unit") === "degF") v = (v - 32) / 1.8;
        nightVals.push([ms(attr(tag, "endDate")), "temp", v]);
      } else if (type === "AppleSleepingBreathingDisturbances") {
        nightVals.push([ms(attr(tag, "endDate")), "disturb", +attr(tag, "value")]);
      } else if (type === "SleepAnalysis") {
        const st = STAGE[attr(tag, "value")];
        if (st === undefined) return;
        const seg = { s: ms(start), e: ms(attr(tag, "endDate")), st, src: attr(tag, "sourceName") || "", tz: null };
        segs.push(seg);
        if (tag.charCodeAt(tag.length - 1) !== 47) target = seg; // has children: maybe its time zone
      } else {
        return;
      }
      records++;
    }

    function workout(tag) {
      target = null;
      const type = (attr(tag, "workoutActivityType") || "").replace("HKWorkoutActivityType", "");
      const start = attr(tag, "startDate");
      if (!start) return;
      let min = +attr(tag, "duration") || 0;
      const du = attr(tag, "durationUnit");
      if (du === "s" || du === "sec") min /= 60;
      else if (du === "hr") min *= 60;
      const td = attr(tag, "totalDistance");
      const te = attr(tag, "totalEnergyBurned");
      const end = attr(tag, "endDate");
      current = {
        s: ms(start),
        e: end ? ms(end) : ms(start) + min * 60000,
        tz: null,
        type,
        min,
        km: td ? toKm(+td, attr(tag, "totalDistanceUnit")) : 0,
        kcal: te ? toKcal(+te, attr(tag, "totalEnergyBurnedUnit")) : 0,
      };
      workouts.push(current);
      target = current;
      records++;
    }

    function workoutStat(tag) {
      if (!current) return;
      const type = attr(tag, "type") || "";
      const sum = attr(tag, "sum");
      if (!sum) return;
      if (type.endsWith("ActiveEnergyBurned") && !current.kcal) current.kcal = toKcal(+sum, attr(tag, "unit"));
      else if (type.indexOf("Distance") >= 0 && !current.km) current.km = toKm(+sum, attr(tag, "unit"));
    }

    function metadata(tag) {
      if (!target || target.tz) return;
      const tz = attr(tag, "value");
      if (tz) {
        target.tz = tz;
        places.push([target.s, tz]);
      }
    }

    function summary(tag) {
      target = null;
      const k = attr(tag, "dateComponents");
      if (!k) return;
      rings.set(k, {
        active: toKcal(+attr(tag, "activeEnergyBurned") || 0, attr(tag, "activeEnergyBurnedUnit")),
        moveGoal: toKcal(+attr(tag, "activeEnergyBurnedGoal") || 0, attr(tag, "activeEnergyBurnedUnit")),
        ex: +attr(tag, "appleExerciseTime") || 0,
        exGoal: +attr(tag, "appleExerciseTimeGoal") || 0,
        stand: +attr(tag, "appleStandHours") || 0,
        standGoal: +attr(tag, "appleStandHoursGoal") || 0,
      });
      records++;
    }

    // Feed decoded text; returns the unread remainder (a tag cut off at the chunk's end).
    function feed(text) {
      let i = 0;
      const n = text.length;
      for (;;) {
        i = text.indexOf("<", i);
        if (i < 0) return "";
        if (i + 1 >= n) return text.slice(i);
        const c = text.charCodeAt(i + 1);
        // R(ecord), W(orkout...), A(ctivitySummary), M(etadataEntry), / (closing tag)
        if (c !== 82 && c !== 87 && c !== 65 && c !== 77 && c !== 47) { i++; continue; }
        const end = text.indexOf(">", i);
        if (end < 0) return text.slice(i);
        if (c === 77) {
          if (target && text.startsWith('<MetadataEntry key="HKTimeZone"', i)) metadata(text.slice(i, end));
        } else if (c === 82) {
          if (text.startsWith("<Record ", i)) record(text.slice(i, end));
        } else if (c === 87) {
          if (text.startsWith("<Workout ", i)) workout(text.slice(i, end));
          else if (text.startsWith("<WorkoutStatistics ", i)) workoutStat(text.slice(i, end));
        } else if (c === 65) {
          if (text.startsWith("<ActivitySummary ", i)) summary(text.slice(i, end));
        } else if (text.startsWith("</Workout>", i)) {
          current = null;
          target = null;
        } else if (text.startsWith("</Record>", i)) {
          target = null;
        }
        i = end + 1;
        if (i >= n) return "";
      }
    }

    // ---------- sleep, one night ----------
    function sleepNight(key, segs) {
      const bySrc = new Map();
      for (const g of segs) {
        let a = bySrc.get(g.src);
        if (!a) bySrc.set(g.src, (a = []));
        a.push(g);
      }
      // Prefer a source that records stages (the Watch), then the most sleep.
      let best = null, bestScore = -1;
      for (const [src, list] of bySrc) {
        let asleep = 0, staged = false;
        for (const g of list) {
          if (g.st >= 1 && g.st <= 4) asleep += g.e - g.s;
          if (g.st >= 2 && g.st <= 4) staged = true;
        }
        if (!asleep) continue;
        const score = asleep + (staged ? 1e12 : 0);
        if (score > bestScore) { bestScore = score; best = src; }
      }
      if (best === null) return null;
      const asleep = bySrc.get(best).filter((g) => g.st >= 1 && g.st <= 4).sort((a, b) => a.s - b.s);

      // Sleep that starts between 12:00 and 18:00 is a nap; everything else is the night.
      const isNap = (g) => g.sc >= 12 * 60 && g.sc < 18 * 60;
      const main = { segs: asleep.filter((g) => !isNap(g)) };
      let nap = 0;
      for (const g of asleep) if (isNap(g)) nap += g.e - g.s;
      if (!main.segs.length) return { nap_min: nap / 60000 };

      const stage = [0, 0, 0, 0, 0];
      for (const g of main.segs) stage[g.st] += g.e - g.s;
      // Wake-ups: gaps of a minute or more between stretches of sleep. A gap of more than
      // three hours is a day spent up, not time awake in the night.
      let wakeups = 0, awake = 0, reach = main.segs[0].e;
      for (let k = 1; k < main.segs.length; k++) {
        const g = main.segs[k];
        const gap = g.s - reach;
        if (gap >= 60000 && gap <= 3 * 3600000) { wakeups++; awake += gap; }
        if (g.e > reach) reach = g.e;
      }
      const first = main.segs[0];
      let last = main.segs[0];
      for (const g of main.segs) if (g.e > last.e) last = g;
      const rel = (c, d) => c - (d === key ? 0 : 1440 * Math.round((ms(key + " 00:00:00 +0000") - ms(d + " 00:00:00 +0000")) / 86400000));
      const bed = rel(first.sc, first.sd);
      const wake = rel(last.ec, last.ed);

      // Time in bed from any source's InBed records around the night.
      let ib0 = Infinity, ib1 = -Infinity;
      for (const g of segs) {
        if (g.st !== 0) continue;
        if (g.e < first.s - 3 * 3600000 || g.s > last.e + 3 * 3600000) continue;
        if (g.s < ib0) ib0 = g.s;
        if (g.e > ib1) ib1 = g.e;
      }
      const sleepMs = stage[1] + stage[2] + stage[3] + stage[4];
      const M = 60000;
      return {
        sleep_min: sleepMs / M,
        core_min: stage[2] / M,
        deep_min: stage[3] / M,
        rem_min: stage[4] / M,
        unspec_min: stage[1] / M,
        awake_min: awake / M,
        wakeups,
        bed,
        wake,
        nap_min: nap / M,
        eff: sleepMs + awake > 0 ? (100 * sleepMs) / (sleepMs + awake) : null,
        inbed_min: ib1 > ib0 ? Math.max(ib1, last.e) / M - Math.min(ib0, first.s) / M : null,
        staged: stage[2] + stage[3] + stage[4] > 0 ? 1 : 0,
      };
    }

    function finish() {
      // ---- where you were: runs of one time zone, from the records that carry one
      places.sort((a, b) => a[0] - b[0]);
      const runs = [];
      for (const [t, tz] of places) {
        if (zoneOffset(tz, t) === null) continue;
        const r = runs[runs.length - 1];
        if (r && r.tz === tz) r.b = t;
        else runs.push({ a: t, b: t, tz });
      }
      // The zone at time t: the run holding t, else the nearer of the runs around it.
      function zoneAt(t) {
        if (!runs.length) return null;
        let lo = 0, hi = runs.length - 1;
        while (lo < hi) {
          const mid = (lo + hi + 1) >> 1;
          if (runs[mid].a <= t) lo = mid; else hi = mid - 1;
        }
        const r = runs[lo];
        if (t < r.a) return r.tz; // before the first
        const next = runs[lo + 1];
        if (t <= r.b || !next) return r.tz;
        return t - r.b <= next.a - t ? r.tz : next.tz;
      }
      const fallback = exportOff || 0;
      const offAt = (t, tz) => {
        const z = tz || zoneAt(t);
        const o = z ? zoneOffset(z, t) : null;
        return o === null ? fallback : o;
      };
      const at = (t, tz) => local(t, offAt(t, tz));

      // ---- hours into local days
      const days = new Map();
      const day = (k) => {
        let d = days.get(k);
        if (!d) days.set(k, (d = { sums: {}, avg: {}, hr: [] }));
        return d;
      };
      for (const [h, b] of hours) {
        const t = h * 3600000;
        const d = day(local(t, offAt(t + 1800000)).d);
        for (const key in b.sums) {
          const per = d.sums[key] || (d.sums[key] = {});
          for (const s in b.sums[key]) per[s] = (per[s] || 0) + b.sums[key][s];
        }
        for (const key in b.avg) {
          const [sum, n, min, max] = b.avg[key];
          // The Watch samples heart rate far more often during workouts, so the day's
          // average is taken over hours (each hour's mean counts once), not over samples.
          if (key === "hr") {
            d.hr.push(sum / n);
            if (!(d.hrMin <= min)) d.hrMin = min;
            if (!(d.hrMax >= max)) d.hrMax = max;
            continue;
          }
          const a = d.avg[key] || (d.avg[key] = [0, 0, Infinity, -Infinity]);
          a[0] += sum; a[1] += n;
          if (min < a[2]) a[2] = min;
          if (max > a[3]) a[3] = max;
        }
      }
      for (const [k, r] of rings) day(k).ring = r;
      for (const [t, key, v] of nightVals) {
        const l = at(t);
        const d = day(nightOf(l.d, l.c));
        const a = d.avg[key] || (d.avg[key] = [0, 0, Infinity, -Infinity]);
        a[0] += v; a[1]++;
      }

      // ---- sleep records into nights, each in its own time zone
      const nights = new Map();
      for (const g of segs) {
        const ls = at(g.s, g.tz), le = at(g.e, g.tz);
        g.sd = ls.d; g.sc = ls.c; g.ed = le.d; g.ec = le.c;
        const key = nightOf(le.d, le.c);
        let list = nights.get(key);
        if (!list) nights.set(key, (list = []));
        list.push(g);
      }
      for (const w of workouts) w.d = at(w.s, w.tz).d;

      const keys = [...days.keys(), ...nights.keys()].filter((k) => /^\d{4}-\d\d-\d\d$/.test(k)).sort();
      if (!keys.length) throw new Error("No health records found in this export.");
      const first = keys[0], last = keys[keys.length - 1];
      const dates = [];
      for (let d = first; d <= last; d = addDays(d, 1)) dates.push(d);
      const idx = new Map(dates.map((d, i) => [d, i]));
      const series = {};
      const put = (key, i, v) => {
        if (v === null || v === undefined || !isFinite(v)) return;
        (series[key] || (series[key] = new Array(dates.length).fill(null)))[i] = v;
      };
      for (const [k, d] of days) {
        const i = idx.get(k);
        if (i === undefined) continue;
        for (const key in d.sums) {
          let m = 0;
          for (const s in d.sums[key]) if (d.sums[key][s] > m) m = d.sums[key][s];
          put(key, i, m);
        }
        if (d.hr.length) {
          put("hr", i, d.hr.reduce((a, b) => a + b, 0) / d.hr.length);
          put("hr_min", i, d.hrMin);
          put("hr_max", i, d.hrMax);
        }
        for (const key in d.avg) {
          const [sum, n, min] = d.avg[key];
          put(key, i, sum / n);
          if (key === "spo2") put("spo2_min", i, min);
        }
        const r = d.ring;
        const exRec = d.sums.ex_rec ? Math.max(...Object.values(d.sums.ex_rec)) : null;
        const actRec = d.sums.active_rec ? Math.max(...Object.values(d.sums.active_rec)) : null;
        // The Activity rings are the Watch's own daily totals: use them when the day has them.
        if (r && (r.active || r.ex || r.stand)) {
          put("active_kcal", i, r.active);
          put("exercise_min", i, r.ex);
          put("stand_h", i, r.stand);
          if (r.moveGoal) put("move_goal", i, r.moveGoal);
          if (r.exGoal) put("exercise_goal", i, r.exGoal);
          if (r.standGoal) put("stand_goal", i, r.standGoal);
        } else {
          put("active_kcal", i, actRec);
          put("exercise_min", i, exRec);
        }
      }
      for (const [k, list] of nights) {
        const i = idx.get(k);
        if (i === undefined) continue;
        const n = sleepNight(k, list);
        if (!n) continue;
        for (const key in n) put(key, i, n[key]);
      }
      delete series.ex_rec;
      delete series.staged;
      delete series.active_rec;
      // Rounding keeps the file small; nothing we chart needs more.
      const out = [];
      const round = { hrv: 1, resp: 1, temp: 2, vo2: 1, weight: 1, spo2: 1, spo2_min: 1, walk_km: 2, cycle_km: 2, eff: 1, disturb: 1, hr: 1, whr: 1, rhr: 1 };
      for (const key in series) {
        const f = 10 ** (round[key] || 0);
        series[key] = series[key].map((v) => (v === null ? null : Math.round(v * f) / f));
      }
      // The same session logged by two apps (the Watch and Strava, say): keep the first.
      workouts.sort((a, b) => a.s - b.s);
      const kept = [];
      for (const w of workouts) {
        const dup = kept.find((k) => k.type === w.type && w.s < k.e && k.s < w.e && Math.min(k.e, w.e) - Math.max(k.s, w.s) > 0.5 * Math.min(k.e - k.s, w.e - w.s));
        if (dup) {
          if (!dup.kcal) dup.kcal = w.kcal;
          if (!dup.km) dup.km = w.km;
        } else kept.push(w);
        if (kept.length > 20) kept.shift();
        if (!dup) out.push(w);
      }
      return {
        v: 1,
        first,
        last,
        records,
        sources: [...sources.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8).map((e) => e[0]),
        series,
        workouts: out.map((w) => [w.d, w.type, Math.round(w.min), Math.round(w.kcal), Math.round(w.km * 100) / 100]),
      };
    }

    return { feed, finish, get records() { return records; } };
  }

  // Reads a Blob (export.zip, or a bare export.xml) and returns the per-day result.
  // onProgress(fraction, records) is called as compressed bytes are read.
  async function parse(blob, onProgress) {
    const name = (blob.name || "").toLowerCase();
    const agg = createAggregator();
    let stream, total;
    if (name.endsWith(".xml")) {
      stream = blob.stream();
      total = blob.size;
    } else {
      const ent = await findExportXml(blob);
      if (ent.method !== 8 && ent.method !== 0) throw new Error("This zip uses a compression the browser can't read.");
      total = ent.size;
      stream = blob.slice(ent.start, ent.start + ent.size).stream();
      if (ent.method === 8) {
        let read = 0;
        const count = new TransformStream({
          transform(chunk, ctl) {
            read += chunk.byteLength;
            if (onProgress) onProgress(read / total, agg.records);
            ctl.enqueue(chunk);
          },
        });
        stream = stream.pipeThrough(count).pipeThrough(new DecompressionStream("deflate-raw"));
      }
    }
    const reader = stream.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "", read = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      if (name.endsWith(".xml")) {
        read += value.length;
        if (onProgress) onProgress(Math.min(1, read / total), agg.records);
      }
      rest = agg.feed(rest ? rest + value : value);
    }
    if (onProgress) onProgress(1, agg.records);
    return agg.finish();
  }

  const api = { parse, createAggregator, findExportXml };
  root.HealthCore = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof self !== "undefined" ? self : globalThis);
