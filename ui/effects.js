/* SayDo pointer effects and charts. Runs in the page (st.html with JavaScript enabled).
 *
 * - Hero flashlight: the cursor lights up the wall of quotes behind the headline.
 * - Company cards: tilt and a soft spotlight under the cursor; a click opens the company.
 * - Score trend: drawn with Apache ECharts, loaded only when a chart is on the page.
 *
 * Only transform, CSS variables and one masked layer change per frame, inside
 * requestAnimationFrame. With reduced motion, data saver or a low-end touch device the
 * page stays a still image: the CSS already renders the lit state without this script.
 * Streamlit re-renders often, so binding is idempotent and driven by a MutationObserver.
 */
(() => {
  if (window.__sdFx) { window.__sdFx.scan(); return; }

  const doc = document;
  const mq = (q) => window.matchMedia(q).matches;
  const conn = navigator.connection || {};
  const coarse = mq("(pointer: coarse)");
  const lowEnd = (navigator.hardwareConcurrency || 8) <= 4 || (navigator.deviceMemory || 8) <= 4;
  const still = mq("(prefers-reduced-motion: reduce)") || conn.saveData === true ||
    /(^|-)2g$/.test(conn.effectiveType || "") || (coarse && lowEnd);
  const finePointer = mq("(hover: hover) and (pointer: fine)");
  doc.documentElement.classList.toggle("sd-still", still);

  const ECHARTS = "https://cdn.jsdelivr.net/npm/echarts@6.1.0/dist/echarts.min.js";
  const ECHARTS_SRI = "sha384-C2iskrW/uPW46KzOjrvJIQo4YkV8lkD+QS0CrDN18IIPIpT/g2USu8bTP3nvmIAD";

  /* ------------------------------------------------------------ hero flashlight */
  function bindHero(hero) {
    hero.dataset.fx = "1";
    if (still) return;
    let x = 0, y = 0, tx = 0, ty = 0, raf = 0;
    const place = () => {
      hero.style.setProperty("--x", x.toFixed(1) + "px");
      hero.style.setProperty("--y", y.toFixed(1) + "px");
    };
    const tick = () => {
      x += (tx - x) * 0.2;  // ease toward the pointer so the light feels weighted
      y += (ty - y) * 0.2;
      place();
      raf = Math.abs(tx - x) + Math.abs(ty - y) > 0.4 ? requestAnimationFrame(tick) : 0;
    };
    const aim = (e) => {
      const r = hero.getBoundingClientRect();
      tx = e.clientX - r.left;
      ty = e.clientY - r.top;
      if (!raf) raf = requestAnimationFrame(tick);
    };
    const r = hero.getBoundingClientRect();  // start where the CSS still image puts the light
    x = tx = r.width * 0.74;
    y = ty = r.height * 0.42;
    place();
    hero.addEventListener("pointermove", aim, { passive: true });
    hero.addEventListener("pointerdown", aim, { passive: true });  // touch: tap to move it
  }

  /* ------------------------------------------------------------ company cards */
  function bindCard(card) {
    card.dataset.fx = "1";
    const column = card.closest('[data-testid="stColumn"]');
    if (column) {
      card.classList.add("sd-click");
      card.addEventListener("click", (e) => {
        if (e.target.closest("a")) return;
        const button = column.querySelector("button");  // the card's "View promises"
        if (button) button.click();
      });
    }
    if (still || !finePointer) return;
    let raf = 0, px = 0.5, py = 0.5;
    const paint = () => {
      raf = 0;
      card.style.setProperty("--rx", ((0.5 - py) * 7).toFixed(2) + "deg");
      card.style.setProperty("--ry", ((px - 0.5) * 9).toFixed(2) + "deg");
      card.style.setProperty("--mx", (px * 100).toFixed(1) + "%");
      card.style.setProperty("--my", (py * 100).toFixed(1) + "%");
    };
    card.addEventListener("pointermove", (e) => {
      const r = card.getBoundingClientRect();
      px = (e.clientX - r.left) / r.width;
      py = (e.clientY - r.top) / r.height;
      if (!raf) raf = requestAnimationFrame(paint);
    }, { passive: true });
    card.addEventListener("pointerleave", () => {
      px = py = 0.5;
      if (!raf) raf = requestAnimationFrame(paint);
    });
  }

  /* ------------------------------------------------------------ score trend chart */
  let echartsLoading = null;
  function loadEcharts() {
    if (window.echarts) return Promise.resolve(window.echarts);
    echartsLoading = echartsLoading || new Promise((resolve, reject) => {
      const s = doc.createElement("script");
      s.src = ECHARTS;
      s.integrity = ECHARTS_SRI;
      s.crossOrigin = "anonymous";
      s.onload = () => resolve(window.echarts);
      s.onerror = () => { echartsLoading = null; reject(new Error("echarts failed to load")); };
      doc.head.appendChild(s);
    });
    return echartsLoading;
  }

  function band(from, to, fill, name, ink) {
    return [
      { yAxis: from, name, itemStyle: { color: fill },
        label: { color: ink, position: "right", fontSize: 11, fontWeight: 600 } },
      { yAxis: to },
    ];
  }

  function chartOptions(ec, d) {
    const font = "Inter, system-ui, sans-serif";
    return {
      animation: !still,
      animationDuration: 1000,
      animationEasing: "cubicOut",
      textStyle: { fontFamily: font },
      grid: { left: 40, right: 58, top: 14, bottom: 30 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderWidth: 0,
        padding: [6, 10],
        textStyle: { color: "#fff", fontFamily: font, fontSize: 12 },
        // Quarters come from the database: escape them. Tags open with \u003c because
        // Streamlit's sanitiser drops a script whose text looks like it holds a tag.
        formatter: (p) => `${ec.format.encodeHTML(String(p[0].axisValue))}\u003cbr>` +
          `\u003cb>${Number(p[0].value)}\u003c/b> credibility`,
      },
      xAxis: {
        type: "category", data: d.q, boundaryGap: false,
        axisLine: { lineStyle: { color: "#e3e6ee" } }, axisTick: { show: false },
        axisLabel: { color: "#64748b", fontSize: 11 },
      },
      yAxis: {
        type: "value", min: 0, max: 100, interval: 20,
        splitLine: { lineStyle: { color: "#f1f3f7" } },
        axisLabel: { color: "#94a3b8", fontSize: 11 },
      },
      series: [{
        type: "line", data: d.s, smooth: 0.3,
        symbol: "circle", symbolSize: 9,
        lineStyle: { width: 3, color: "#4f46e5" },
        itemStyle: { color: "#4f46e5", borderColor: "#fff", borderWidth: 2 },
        emphasis: { scale: 1.4 },
        areaStyle: {
          color: new ec.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: "rgba(79, 70, 229, .22)" },
            { offset: 1, color: "rgba(79, 70, 229, 0)" },
          ]),
        },
        markArea: {
          silent: true,
          data: [
            band(70, 100, "rgba(10, 172, 35, .06)", "Strong", "#006c10"),
            band(40, 70, "rgba(251, 179, 21, .08)", "Mixed", "#8a5a00"),
            band(0, 40, "rgba(220, 60, 61, .06)", "Weak", "#b42318"),
          ],
        },
      }],
    };
  }

  function bindChart(el) {
    el.dataset.fx = "1";
    let data;
    try { data = JSON.parse(el.dataset.chart); } catch (e) { return; }
    const canvas = el.querySelector(".sd-chart-canvas");
    if (!canvas) return;
    loadEcharts().then((ec) => {
      if (!el.isConnected) return;
      el.classList.add("sd-chart-on");
      const chart = ec.init(canvas, null, { renderer: "svg" });
      chart.setOption(chartOptions(ec, data));
      new ResizeObserver(() => chart.resize()).observe(canvas);
    }).catch(() => {});  // the text fallback stays visible
  }

  /* ------------------------------------------------------------ binding */
  function scan() {
    doc.querySelectorAll(".sd-hero:not([data-fx])").forEach(bindHero);
    doc.querySelectorAll(".sd-co:not([data-fx])").forEach(bindCard);
    doc.querySelectorAll(".sd-chart:not([data-fx])").forEach(bindChart);
  }
  let queued = false;
  new MutationObserver(() => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; scan(); });
  }).observe(doc.body, { childList: true, subtree: true });

  window.__sdFx = { scan };
  scan();
})();
