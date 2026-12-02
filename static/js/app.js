/* 净像评测台 DenoiseBench · A02 图像去噪与性能评价系统前端逻辑（Vue 3 免构建） */
(function () {
  "use strict";

  const API = async function (path, options) {
    const opts = Object.assign({}, options || {});
    if (opts.body && typeof opts.body === "string") {
      opts.headers = Object.assign({ "Content-Type": "application/json" }, opts.headers || {});
    }
    const response = await fetch(path, opts);
    let data = {};
    try {
      data = await response.json();
    } catch (err) {
      data = { ok: false, error: "服务器返回了无法解析的内容" };
    }
    if (!response.ok || data.ok === false) {
      throw new Error(data.error || "请求失败（" + response.status + "）");
    }
    return data;
  };

  const PALETTE = ["#4f46e5", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444"];

  const app = Vue.createApp({
    data() {
      return {
        presentation: true,
        guided: true,
        barCollapsed: false,
        modeModal: false,
        demoStep: 1,
        demoSteps: [
          { title: "第 1 步 · 注入椒盐噪声", desc: "以当前图像为例注入椒盐噪声（未选择时默认 Lena），脉冲噪点清晰可见，PSNR / SSIM 同步下降；已手动设置的噪声参数会保留。" },
          { title: "第 2 步 · 中值滤波去噪", desc: "选择 5×5 中值滤波并运行，排序取中值可剔除极值点，观察指标回升；窗口和边界方式可现场调节。" },
          { title: "第 3 步 · 四种算法横向对比", desc: "在同一带噪图上运行均值、高斯、中值、双边四种算法，按 PSNR 自动标出本次最优结果。" },
          { title: "第 4 步 · 高斯噪声与智能推荐", desc: "换回 σ=25 高斯噪声，系统仅凭带噪图估计噪声强度，推荐双边滤波并给出 σr≈2.5σ 的匹配参数，运行后对比效果。" },
          { title: "第 5 步 · 批量实验与自动结论", desc: "4 张不同图像 × 6 种噪声条件 × 4 种算法，自动生成 PSNR / SSIM / 耗时曲线与数据驱动的文字结论。" }
        ],
        // 推荐组合只是参数预设，套用后可继续自由修改，不限制任何操作
        recipes: [
          {
            key: "saltpepper-median",
            title: "椒盐噪声 · 中值滤波",
            desc: "5% 椒盐下用中值 5×5，排序取中值直接剔除脉冲点，PSNR 回升明显。",
            tags: ["椒盐 5%", "中值 5×5", "当前图像"],
            noise: { type: "saltpepper", density: 0.05, salt_ratio: 0.5, seed: 42 },
            method: "median",
            ksize: 5,
            action: "denoise"
          },
          {
            key: "gaussian-bilateral",
            title: "高斯噪声 · 双边保边",
            desc: "σ=25 高斯 + 双边 5×5（σr 自动取约 63），观察保边平滑与噪点抑制的折中。",
            tags: ["高斯 σ25", "双边 5×5", "σr≈2.5σ"],
            noise: { type: "gaussian", sigma: 25, seed: 42 },
            method: "bilateral",
            ksize: 5,
            action: "denoise"
          },
          {
            key: "gaussian-window",
            title: "高斯噪声 · 窗口扫描",
            desc: "固定 Lena 与 σ=25，扫描 3/5/7/9/11 窗口，看 PSNR、SSIM 与耗时如何变化。",
            tags: ["Lena 单图", "窗口 3–11", "批量实验"],
            action: "window"
          },
          {
            key: "strong-sp-compare",
            title: "强椒盐 · 四算法对比",
            desc: "20% 椒盐下同时跑四种算法，均值 / 高斯会把噪点抹开，中值仍能保持干净。",
            tags: ["椒盐 20%", "四算法对比", "当前图像"],
            noise: { type: "saltpepper", density: 0.2, salt_ratio: 0.5, seed: 42 },
            method: "median",
            ksize: 5,
            action: "compare"
          }
        ],
        dataset: [],
        currentImage: null,
        ref: null,
        noisy: null,
        result: null,
        noise: { type: "gaussian", sigma: 25, density: 0.05, salt_ratio: 0.5, seed: 42 },
        method: "median",
        ksize: 5,
        gaussianSigma: 1.5,
        sigmaS: 2.0,
        sigmaR: 25,
        autoSigmaR: true,
        boundary: "reflect",
        metrics: null,
        noisyMetrics: null,
        resultMeta: { method: "", label: "", params: null },
        compareResults: [],
        compareBest: "",
        analysis: null,
        showAnalysis: false,
        chartUnavailable: false,
        tab: "compare",
        busy: false,
        busyText: "",
        dragging: false,
        toast: { show: false, text: "", type: "info" },
        toastTimer: null,
        history: [],
        expMode: "noise",
        expMeta: {
          noise: { images: 4, conditions: 6, methods: 4, side: 256 },
          window: { image: "Lena", conditions: 2, methods: 4, windows: [3, 5, 7, 9, 11], side: 256 }
        },
        appliedKey: "",
        exp: { jobId: "", job: null, charts: [], conclusions: [], running: false, timer: null, instances: [] },
        compareChart: null,
        lightbox: { show: false, url: "", label: "" },
        zoom: 1,
        infoMethod: null,
        methods: [
          { key: "mean", label: "均值滤波", short: "均", desc: "邻域平均，速度最快" },
          { key: "gaussian", label: "高斯滤波", short: "高", desc: "按距离加权，平滑自然" },
          { key: "median", label: "中值滤波", short: "中", desc: "排序取中值，抗椒盐" },
          { key: "bilateral", label: "双边滤波", short: "双", desc: "保边平滑，细节更好" }
        ],
        methodInfo: {
          mean: {
            formula: "g(x, y) = (1 / k²) · Σ f(x + i, y + j)",
            detail: "在 k×k 邻域内取算术平均。等价于与全 1 核卷积后再归一化，对高斯噪声有抑制作用，但会同时模糊边缘。",
            complexity: "实现：积分图，单像素 O(1)；复杂度 O(H·W)。"
          },
          gaussian: {
            formula: "G(x, y) = 1 / (2πσ²) · exp(-(x² + y²) / (2σ²))",
            detail: "按空间距离分配权重，距离中心越远权重越小。σ 越大越平滑；可分离为一维行、列两次卷积，核需归一化以保证亮度不漂移。",
            complexity: "实现：可分离卷积，复杂度 O(H·W·k)。"
          },
          median: {
            formula: "g(x, y) = median{ f(x + i, y + j) | (i, j) ∈ k×k }",
            detail: "对邻域像素排序后取中值。椒盐噪声是极端值，排序后会被挤到两端，因此中值滤波能直接剔除脉冲噪声，同时比线性滤波更好地保留边缘。",
            complexity: "实现：滑窗 + 分块 partition，复杂度 O(H·W·k²)。"
          },
          bilateral: {
            formula: "w(p, q) = exp(-‖p - q‖² / 2σs²) · exp(-(I(p) - I(q))² / 2σr²)",
            detail: "同时考虑空间距离与灰度差：灰度差大的邻域权重接近 0，因此跨边缘的像素不会被平均，实现保边去噪。σr 越大越接近高斯滤波。",
            complexity: "实现：k² 次偏移累加，复杂度 O(H·W·k²)。"
          }
        },
        doc: null
      };
    },

    computed: {
      methodLabel() {
        const item = this.methods.find((m) => m.key === this.method);
        return item ? item.label : "";
      },
      resultLabel() {
        return this.resultMeta.label || this.methodLabel;
      },
      compareBestLabel() {
        const item = this.compareResults.find((r) => r.method === this.compareBest);
        return item ? item.label : "";
      },
      psnrDelta() {
        if (!this.metrics || !this.noisyMetrics) return null;
        return this.metrics.psnr - this.noisyMetrics.psnr;
      },
      ssimDelta() {
        if (!this.metrics || !this.noisyMetrics) return null;
        return this.metrics.ssim - this.noisyMetrics.ssim;
      },
      currentKey() {
        return JSON.stringify([
          this.noise.type,
          this.noise.sigma,
          this.noise.density,
          this.noise.salt_ratio,
          this.noise.seed,
          this.method,
          this.ksize,
          this.boundary,
          this.gaussianSigma,
          this.sigmaS,
          this.sigmaR
        ]);
      },
      isStale() {
        return Boolean(this.result && this.appliedKey && this.appliedKey !== this.currentKey);
      },
      expWindowHint() {
        const meta = this.expMeta.window;
        return (
          "固定 " + meta.image + " 与 " + meta.conditions + " 种噪声条件，比较 " +
          meta.methods + " 种算法在 " + meta.windows.join("/") + " 窗口下的 PSNR、SSIM 与耗时。"
        );
      },
      expNoiseHint() {
        const meta = this.expMeta.noise;
        return (
          "覆盖 " + meta.images + " 张不同内容的内置图像与 " + meta.conditions +
          " 种噪声条件，运行后自动生成 PSNR / SSIM / 耗时曲线。"
        );
      }
    },

    async mounted() {
      window.addEventListener("keydown", this.onKeydown);
      window.addEventListener("resize", this.onResize);
      this.restoreMode();
      await this.loadDemo();
      // 直接进入引导演示时从“只有参考图”的干净状态开始，避免首屏缓存看起来像第 1 步已经跑完
      if (this.presentation && this.guided && !this.modeModal) this.resetWorkbenchForDemo();
      this.loadExperimentMeta();
      this.$nextTick(this.renderCompareChart);
    },

    beforeUnmount() {
      window.removeEventListener("keydown", this.onKeydown);
      window.removeEventListener("resize", this.onResize);
      if (this.exp.timer) clearTimeout(this.exp.timer);
      if (this.compareChart) this.compareChart.dispose();
      this.disposeExpCharts();
    },

    methods: {
      methodName(key) {
        const item = this.methods.find((m) => m.key === key);
        return item ? item.label : key;
      },

      psnrText(value) {
        if (value === null || value === undefined) return "—";
        return Number(value) >= 99.99 ? "∞" : Number(value).toFixed(2);
      },

      formatDelta(value, digits) {
        if (value === null || value === undefined) return "—";
        const d = digits === undefined ? 2 : digits;
        return (value >= 0 ? "+" : "") + value.toFixed(d);
      },

      deltaClass(value) {
        if (value === null || value === undefined || Math.abs(value) < 1e-9) return "muted";
        return value > 0 ? "up" : "down";
      },

      notify(text, type) {
        this.toast = { show: true, text: text, type: type || "info" };
        if (this.toastTimer) clearTimeout(this.toastTimer);
        this.toastTimer = setTimeout(() => {
          this.toast.show = false;
        }, 2600);
      },

      async withBusy(text, task) {
        if (this.busy) return false;
        this.busy = true;
        this.busyText = text;
        try {
          await task();
          return true;
        } catch (error) {
          this.notify(error.message, "error");
          return false;
        } finally {
          this.busy = false;
          this.busyText = "";
        }
      },

      async loadDemo() {
        try {
          const data = await API("/api/demo");
          this.applySnapshot(data.snapshot);
        } catch (error) {
          this.notify(error.message, "error");
          try {
            const data = await API("/api/dataset");
            this.dataset = data.items;
            if (this.dataset.length) await this.selectImage(this.dataset[0]);
          } catch (inner) {
            this.notify(inner.message, "error");
          }
        }
        // 快照里的图库是构建时生成的，这里补上运行期上传的图片
        try {
          const live = await API("/api/dataset");
          if (live.items && live.items.length) this.dataset = live.items;
        } catch (error) {
          /* 图库刷新失败不影响首屏 */
        }
      },

      applySnapshot(snap) {
        if (!snap) return;
        this.dataset = snap.dataset || this.dataset;
        this.currentImage = snap.image;
        this.ref = snap.image ? { id: snap.image.id, url: snap.image.url, w: snap.image.w, h: snap.image.h } : null;
        this.noisy = snap.noisy;
        this.result = snap.result;
        this.metrics = snap.metrics;
        this.noisyMetrics = snap.noisy_metrics;
        this.noise = {
          type: snap.noise.type,
          sigma: snap.noise.sigma || 25,
          density: snap.noise.density || 0.05,
          salt_ratio: snap.noise.salt_ratio === undefined ? 0.5 : snap.noise.salt_ratio,
          seed: snap.noise.seed === undefined ? 42 : snap.noise.seed
        };
        this.method = snap.filter.method;
        this.ksize = snap.filter.ksize;
        this.gaussianSigma = snap.filter.gaussian_sigma;
        this.sigmaS = snap.filter.sigma_s;
        this.sigmaR = snap.filter.sigma_r;
        this.boundary = snap.filter.boundary || "reflect";
        this.compareResults = snap.compare || [];
        this.compareBest = snap.best_method || "";
        this.resultMeta = {
          method: snap.filter.method,
          label: this.methodName(snap.filter.method),
          params: {
            ksize: snap.filter.ksize,
            boundary: snap.filter.boundary,
            gaussian_sigma: snap.filter.gaussian_sigma,
            sigma_s: snap.filter.sigma_s,
            sigma_r: snap.filter.sigma_r
          }
        };
        this.analysis = snap.analysis || null;
        this.showAnalysis = false;
        this.tab = "compare";
        this.demoStep = 1;
        this.appliedKey = this.currentKey;
      },

      async setNoiseType(type) {
        if (this.busy || this.noise.type === type) return;
        this.noise.type = type;
        if (this.ref) await this.generateNoise();
      },

      async selectImage(item) {
        if (this.busy) {
          this.notify("正在处理中，请稍候再切换图像", "info");
          return;
        }
        const imageChanged = Boolean(this.currentImage && this.currentImage.id !== item.id);
        if (this.presentation && imageChanged) {
          this.guided = true;
          this.demoStep = 1;
          this.tab = "compare";
          this.barCollapsed = false;
          this.notify("已切换图像，演示步骤已回到第 1 步", "info");
        }
        this.currentImage = item;
        this.ref = { id: item.id, url: item.url, w: item.w, h: item.h };
        this.noisy = null;
        this.result = null;
        this.metrics = null;
        this.noisyMetrics = null;
        this.resultMeta = { method: "", label: "", params: null };
        this.compareResults = [];
        this.analysis = null;
        this.showAnalysis = false;
        await this.generateNoise();
      },

      async generateNoise() {
        if (!this.ref) {
          this.notify("请先选择一张图像", "info");
          return false;
        }
        return this.withBusy("正在注入噪声…", () => this.applyNoise());
      },

      // 真正执行噪声注入；上传流程在自身 busy 内直接复用它，避免嵌套 withBusy 被短路
      async applyNoise() {
        const data = await API("/api/noise", {
          method: "POST",
          body: JSON.stringify({
            ref_id: this.ref.id,
            type: this.noise.type,
            sigma: this.noise.sigma,
            density: this.noise.density,
            salt_ratio: this.noise.salt_ratio,
            seed: this.noise.seed
          })
        });
        this.ref = data.ref;
        this.noisy = data.noisy;
        this.noisyMetrics = data.noisy_metrics;
        if (this.autoSigmaR) this.updateAutoSigmaR();
        this.result = null;
        this.metrics = null;
        this.resultMeta = { method: "", label: "", params: null };
        this.appliedKey = "";
        this.compareResults = [];
        this.compareBest = "";
        this.analysis = null;
        this.showAnalysis = false;
        return true;
      },

      updateAutoSigmaR() {
        if (this.noise.type === "gaussian") {
          this.sigmaR = Math.min(100, Math.max(20, Math.round(2.5 * this.noise.sigma)));
        } else if (this.noise.type === "saltpepper") {
          this.sigmaR = 25;
        }
      },

      async runDenoise() {
        if (!this.noisy) {
          this.notify("请先生成带噪图像", "info");
          return false;
        }
        return this.withBusy("正在去噪…", () => this.applyDenoise());
      },

      async applyDenoise() {
        const data = await API("/api/denoise", {
          method: "POST",
          body: JSON.stringify({
            ref_id: this.ref.id,
            noisy_id: this.noisy.id,
            method: this.method,
            ksize: this.ksize,
            boundary: this.boundary,
            gaussian_sigma: this.gaussianSigma,
            sigma_s: this.sigmaS,
            sigma_r: this.sigmaR
          })
        });
        this.result = data.result;
        this.metrics = data.metrics;
        this.noisyMetrics = data.noisy_metrics;
        this.resultMeta = { method: data.method, label: data.method_label, params: data.params };
        this.appliedKey = this.currentKey;
        await this.loadHistory();
        this.notify(data.method_label + "完成 · PSNR " + data.metrics.psnr + " dB", "success");
        return true;
      },

      async runCompare() {
        if (!this.noisy) {
          this.notify("请先生成带噪图像", "info");
          return false;
        }
        return this.withBusy("正在运行四种算法…", () => this.applyCompare());
      },

      async applyCompare() {
        const data = await API("/api/compare", {
          method: "POST",
          body: JSON.stringify({
            ref_id: this.ref.id,
            noisy_id: this.noisy.id,
            ksize: this.ksize,
            boundary: this.boundary,
            gaussian_sigma: this.gaussianSigma,
            sigma_s: this.sigmaS,
            sigma_r: this.sigmaR
          })
        });
        // 对比只在下方展示四种算法结果，不改写用户已选算法与主结果面板
        this.compareResults = data.results;
        this.compareBest = data.best_method;
        this.noisyMetrics = data.noisy_metrics;
        this.$nextTick(this.renderCompareChart);
        this.notify("对比完成 · PSNR 最优：" + data.best_label, "success");
        return true;
      },

      async applyRecipe(recipe) {
        if (this.busy || this.exp.running) return;
        const action = recipe.action || "denoise";
        if (action === "window") {
          this.setExpMode("window");
          this.tab = "experiment";
          await this.$nextTick();
          await this.startExperiment();
          return;
        }
        if (!this.ref) {
          const target = this.dataset.find((item) => item.id === "ds_lena") || this.dataset[0];
          if (!target) {
            this.notify("图库为空，请先上传一张图片", "error");
            return;
          }
          this.currentImage = target;
          this.ref = { id: target.id, url: target.url, w: target.w, h: target.h };
        }
        const ok = await this.withBusy("正在应用指引…", async () => {
          Object.assign(this.noise, recipe.noise || {});
          if (recipe.method) this.method = recipe.method;
          if (recipe.ksize) this.ksize = recipe.ksize;
          if (recipe.boundary) this.boundary = recipe.boundary;
          await this.applyNoise();
          if (action === "compare") {
            this.tab = "compare";
            await this.$nextTick();
            await this.applyCompare();
          } else {
            await this.applyDenoise();
          }
        });
        if (ok) {
          const stage = document.querySelector("#stageCard");
          if (stage) stage.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      },

      async runAnalyze() {
        if (!this.noisy) {
          this.notify("请先生成带噪图像", "info");
          return false;
        }
        return this.withBusy("正在分析噪声…", async () => {
          const data = await API("/api/analyze", {
            method: "POST",
            body: JSON.stringify({ noisy_id: this.noisy.id })
          });
          this.analysis = data.analysis;
          this.showAnalysis = true;
          this.applyRecommendation(data.analysis.recommendation);
          this.notify("检测结果：" + data.analysis.noise_label + " · 已填入推荐参数", "info");
        });
      },

      applyRecommendation(rec) {
        if (!rec) return;
        this.method = rec.method;
        this.ksize = rec.ksize;
        this.gaussianSigma = rec.gaussian_sigma;
        this.sigmaS = rec.sigma_s;
        this.sigmaR = rec.sigma_r;
        this.notify("已应用推荐参数，可继续微调", "success");
      },

      async saveResult() {
        if (!this.result) {
          this.notify("当前没有可保存的结果", "info");
          return;
        }
        return this.withBusy("正在保存…", async () => {
          const data = await API("/api/save", {
            method: "POST",
            body: JSON.stringify({
              result_id: this.result.id,
              note: this.currentImage ? this.currentImage.name : ""
            })
          });
          this.notify("已保存：" + data.folder + "/" + data.name, "success");
        });
      },

      onUpload(event) {
        const file = event.target.files && event.target.files[0];
        if (file) this.uploadFile(file);
        event.target.value = "";
      },

      onDrop(event) {
        this.dragging = false;
        const file = event.dataTransfer && event.dataTransfer.files[0];
        if (file) this.uploadFile(file);
      },

      async uploadFile(file) {
        if (!/^image\//.test(file.type)) {
          this.notify("请上传图片文件", "error");
          return;
        }
        if (this.busy) {
          this.notify("正在处理中，请稍候再上传", "info");
          return;
        }
        await this.withBusy("正在上传…", async () => {
          const form = new FormData();
          form.append("file", file);
          const data = await API("/api/upload", { method: "POST", body: form });
          const image = data.image;
          this.dataset = [image].concat(this.dataset);
          this.currentImage = image;
          this.ref = { id: image.id, url: image.url, w: image.w, h: image.h };
          this.noisy = null;
          this.result = null;
          this.metrics = null;
          this.noisyMetrics = null;
          this.resultMeta = { method: "", label: "", params: null };
          this.compareResults = [];
          this.analysis = null;
          this.showAnalysis = false;
          await this.applyNoise();
          this.notify("已载入 " + image.name + (image.resized ? "（已等比缩放）" : ""), "success");
        });
      },

      async loadExperimentMeta() {
        try {
          const data = await API("/api/experiment/meta");
          if (data.meta) this.expMeta = data.meta;
        } catch (error) {
          /* 元信息获取失败时沿用默认值 */
        }
      },

      async cleanupRuntime() {
        if (this.busy) return;
        try {
          const data = await API("/api/cleanup", { method: "POST" });
          const result = data.result;
          this.notify("已清理 " + result.removed + " 个旧文件，释放 " + result.freed_mb + " MB", "success");
          await this.loadHistory();
        } catch (error) {
          this.notify(error.message, "error");
        }
      },

      async loadHistory() {
        try {
          const data = await API("/api/history");
          this.history = data.items;
        } catch (error) {
          /* 历史读取失败不打断主流程 */
        }
      },

      async deleteImage(item) {
        if (this.busy || !item || !item.uploaded) return;
        if (!window.confirm("确定删除这张上传图？相关历史记录会一并移除，文件不可恢复。")) return;
        try {
          const data = await API("/api/upload/" + item.id, { method: "DELETE" });
          this.dataset = this.dataset.filter((x) => x.id !== item.id);
          if (this.currentImage && this.currentImage.id === item.id) {
            const next = this.dataset.find((x) => !x.uploaded) || this.dataset[0];
            if (next) await this.selectImage(next);
          }
          await this.loadHistory();
          const extra = data.removed_history ? "，并清理 " + data.removed_history + " 条历史" : "";
          this.notify("已删除上传图" + extra, "success");
        } catch (error) {
          this.notify(error.message, "error");
        }
      },

      async deleteHistory(id) {
        try {
          await API("/api/history/" + id, { method: "DELETE" });
          await this.loadHistory();
          this.notify("记录已删除", "success");
        } catch (error) {
          this.notify(error.message, "error");
        }
      },

      async clearHistory() {
        if (!this.history.length) {
          this.notify("当前没有历史记录", "info");
          return;
        }
        if (!window.confirm("确定清空全部 " + this.history.length + " 条记录？图片文件不会立即删除，可在「清理旧缓存」时回收。")) {
          return;
        }
        try {
          const data = await API("/api/history", { method: "DELETE" });
          this.history = [];
          this.notify("已清空 " + data.removed + " 条记录", "success");
        } catch (error) {
          this.notify(error.message, "error");
        }
      },

      switchTab(tab) {
        this.tab = tab;
        if (tab === "history") this.loadHistory();
        if (tab === "compare") this.$nextTick(this.renderCompareChart);
        if (tab === "experiment") this.$nextTick(this.renderExpCharts);
      },

      setExpMode(mode) {
        if (this.expMode === mode || this.exp.running) return;
        this.expMode = mode;
        this.disposeExpCharts();
        this.exp.jobId = "";
        this.exp.job = null;
        this.exp.charts = [];
        this.exp.conclusions = [];
      },

      async startExperiment() {
        if (this.exp.running) return false;
        this.disposeExpCharts();
        this.exp.charts = [];
        this.exp.conclusions = [];
        this.exp.running = true;
        if (this.exp.timer) clearTimeout(this.exp.timer);
        try {
          const builtin = this.dataset.filter((item) => String(item.id).startsWith("ds_")).slice(0, 4);
          const payload = this.expMode === "window"
            ? {
                mode: "window",
                image_id: (this.dataset.find((item) => item.id === "ds_lena") || builtin[0] || {}).id
              }
            : {
                mode: "noise",
                image_ids: (builtin.length >= 2 ? builtin : this.dataset.slice(0, 4)).map((item) => item.id)
              };
          const started = await API("/api/experiment", {
            method: "POST",
            body: JSON.stringify(payload)
          });
          this.exp.jobId = started.job_id;
          this.exp.job = {
            status: "running",
            progress: 0,
            message: "正在初始化实验…",
            csv_url: "",
            summary_url: ""
          };
          this.pollExperiment();
          return true;
        } catch (error) {
          this.exp.running = false;
          this.notify(error.message, "error");
          return false;
        }
      },

      async waitExperiment(timeout) {
        const limit = timeout || 180000;
        const started = Date.now();
        while (this.exp.running && Date.now() - started < limit) {
          await new Promise((resolve) => setTimeout(resolve, 400));
        }
        return Boolean(!this.exp.running && this.exp.job && this.exp.job.status === "done");
      },

      async pollExperiment() {
        try {
          const data = await API("/api/experiment/" + this.exp.jobId);
          const job = data.job;
          this.exp.job = job;
          if (job.status === "done") {
            this.exp.running = false;
            this.exp.charts = job.charts;
            this.exp.conclusions = job.conclusions;
            await this.$nextTick();
            this.renderExpCharts();
            this.notify("批量实验完成 · " + job.total + " 组结果", "success");
          } else if (job.status === "error") {
            this.exp.running = false;
            this.notify(job.message, "error");
          } else {
            this.exp.timer = setTimeout(() => this.pollExperiment(), 700);
          }
        } catch (error) {
          this.exp.running = false;
          this.notify(error.message, "error");
        }
      },

      disposeExpCharts() {
        (this.exp.instances || []).forEach((chart) => {
          try {
            chart.dispose();
          } catch (error) {
            /* ignore */
          }
        });
        this.exp.instances = [];
      },

      chartBase(chart) {
        const isBar = chart.type === "bar";
        return {
          color: PALETTE,
          tooltip: { trigger: "axis", confine: true },
          legend: { top: 4, icon: "roundRect", itemWidth: 12, itemHeight: 8, textStyle: { color: "#475569" } },
          grid: { left: 52, right: 22, top: 46, bottom: 38 },
          xAxis: {
            type: "category",
            data: chart.x,
            name: chart.x_name || "",
            boundaryGap: isBar,
            axisLine: { lineStyle: { color: "#dbe3ef" } },
            axisLabel: { color: "#64748b" },
            nameTextStyle: { color: "#94a3b8" }
          },
          yAxis: {
            type: "value",
            name: chart.y_name || "",
            scale: true,
            axisLabel: { color: "#64748b" },
            splitLine: { lineStyle: { color: "#eef2f8" } },
            nameTextStyle: { color: "#94a3b8" }
          },
          toolbox: {
            right: 10,
            top: 0,
            feature: { saveAsImage: { title: "导出 PNG", backgroundColor: "#ffffff", pixelRatio: 2 } }
          },
          series: (chart.series || []).map((series) => ({
            name: series.name,
            type: isBar ? "bar" : "line",
            data: series.data,
            smooth: false,
            symbol: "circle",
            symbolSize: 6,
            barMaxWidth: 28,
            itemStyle: { borderRadius: isBar ? [6, 6, 0, 0] : 0 },
            lineStyle: { width: 2.4 },
            emphasis: { focus: "series" }
          }))
        };
      },

      renderExpCharts() {
        if (this.tab !== "experiment" || !this.exp.charts.length) return;
        this.disposeExpCharts();
        this.exp.instances = [];
        this.exp.charts.forEach((chart, index) => {
          const el = document.getElementById("expChart" + index);
          if (!el) return;
          if (!window.echarts) {
            this.chartUnavailable = true;
            return;
          }
          const instance = window.echarts.init(el);
          instance.setOption(this.chartBase(chart));
          this.exp.instances.push(instance);
        });
      },

      renderCompareChart() {
        if (this.tab !== "compare" || !this.compareResults.length) return;
        const el = document.getElementById("compareChart");
        if (!el) return;
        if (!window.echarts) {
          this.chartUnavailable = true;
          return;
        }
        if (this.compareChart) {
          this.compareChart.dispose();
          this.compareChart = null;
        }
        const chart = window.echarts.init(el);
        const labels = this.compareResults.map((item) => item.label);
        const data = this.compareResults.map((item) => ({
          value: item.metrics.psnr,
          itemStyle: {
            color: item.method === this.compareBest ? "#4f46e5" : "#a5b4fc",
            borderRadius: [8, 8, 0, 0]
          }
        }));
        chart.setOption({
          color: PALETTE,
          grid: { left: 52, right: 24, top: 40, bottom: 36 },
          tooltip: {
            trigger: "axis",
            confine: true,
            valueFormatter: (value) => value + " dB"
          },
          xAxis: {
            type: "category",
            data: labels,
            axisLine: { lineStyle: { color: "#dbe3ef" } },
            axisLabel: { color: "#475569" }
          },
          yAxis: {
            type: "value",
            name: "PSNR / dB",
            scale: true,
            splitLine: { lineStyle: { color: "#eef2f8" } },
            axisLabel: { color: "#64748b" },
            nameTextStyle: { color: "#94a3b8" }
          },
          series: [{
            type: "bar",
            data: data,
            barMaxWidth: 54,
            label: {
              show: true,
              position: "top",
              formatter: "{c} dB",
              color: "#334155",
              fontWeight: 600
            }
          }]
        });
        this.compareChart = chart;
      },

      onResize() {
        if (this.compareChart) this.compareChart.resize();
        (this.exp.instances || []).forEach((chart) => chart.resize());
      },

      openLightbox(url, label) {
        if (!url) return;
        this.zoom = 1;
        this.lightbox = { show: true, url: url, label: label || "预览" };
      },

      closeLightbox() {
        this.lightbox.show = false;
      },

      onZoom(event) {
        const next = this.zoom + (event.deltaY < 0 ? 0.15 : -0.15);
        this.zoom = Math.min(4, Math.max(0.5, Number(next.toFixed(2))));
      },

      resetExperiment() {
        if (this.exp.timer) clearTimeout(this.exp.timer);
        this.disposeExpCharts();
        this.exp = {
          jobId: "",
          job: null,
          charts: [],
          conclusions: [],
          running: false,
          timer: null,
          instances: []
        };
      },

      restoreMode() {
        let saved = "";
        try {
          saved = window.localStorage.getItem("a02-mode") || "";
        } catch (error) {
          saved = "";
        }
        if (saved === "free") {
          this.presentation = false;
        } else if (saved === "guided") {
          this.presentation = true;
        } else {
          this.modeModal = true;
        }
      },

      rememberMode(mode) {
        try {
          window.localStorage.setItem("a02-mode", mode);
        } catch (error) {
          /* 隐私模式下无法写入，不影响使用 */
        }
      },

      chooseMode(mode) {
        this.modeModal = false;
        this.rememberMode(mode);
        this.barCollapsed = false;
        if (mode === "free") {
          this.presentation = false;
          return;
        }
        this.presentation = true;
        this.guided = true;
        this.demoStep = 1;
        this.resetWorkbenchForDemo();
      },

      resetWorkbenchForDemo() {
        this.noisy = null;
        this.result = null;
        this.metrics = null;
        this.noisyMetrics = null;
        this.resultMeta = { method: "", label: "", params: null };
        this.appliedKey = "";
        this.compareResults = [];
        this.compareBest = "";
        this.analysis = null;
        this.showAnalysis = false;
      },

      async enterPresentation() {
        const hasWork = Boolean(
          this.result || this.compareResults.length || this.exp.charts.length || this.exp.running
        );
        if (hasWork && !window.confirm("进入演示模式会重置当前工作台并回到第 1 步，是否继续？")) {
          return;
        }
        this.resetExperiment();
        this.rememberMode("guided");
        this.presentation = true;
        this.guided = true;
        this.barCollapsed = false;
        this.demoStep = 1;
        await this.loadDemo();
        this.resetWorkbenchForDemo();
        this.$nextTick(this.renderCompareChart);
      },

      exitPresentation() {
        this.presentation = false;
        this.rememberMode("free");
      },

      async restartDemo() {
        this.resetExperiment();
        this.guided = true;
        this.barCollapsed = false;
        this.demoStep = 1;
        await this.loadDemo();
        this.resetWorkbenchForDemo();
        this.$nextTick(this.renderCompareChart);
      },

      async nextStep() {
        if (this.busy || !this.guided) return;
        if (this.demoStep > 5) return;
        const step = this.demoStep;
        let ok = true;
        if (step === 1) {
          // 保留用户当前选择的图像（默认仍是 Lena），只在噪声类型不是椒盐时才套用演示默认值
          const current = this.currentImage && this.dataset.find((item) => item.id === this.currentImage.id);
          const target = current || this.dataset.find((item) => item.id === "ds_lena") || this.dataset[0];
          if (target) {
            this.currentImage = target;
            this.ref = { id: target.id, url: target.url, w: target.w, h: target.h };
          }
          if (this.noise.type !== "saltpepper") {
            this.noise.type = "saltpepper";
            this.noise.density = 0.05;
            this.noise.salt_ratio = 0.5;
            this.noise.seed = 42;
          }
          this.tab = "compare";
          ok = await this.generateNoise();
        } else if (step === 2) {
          this.method = "median";
          this.ksize = 5;
          this.boundary = "reflect";
          ok = await this.runDenoise();
        } else if (step === 3) {
          ok = await this.runCompare();
        } else if (step === 4) {
          this.noise.type = "gaussian";
          this.noise.sigma = 25;
          this.noise.seed = 42;
          ok = await this.generateNoise();
          if (ok) ok = await this.runAnalyze();
          if (ok) ok = await this.runDenoise();
        } else if (step === 5) {
          this.setExpMode("noise");
          this.tab = "experiment";
          await this.$nextTick();
          ok = await this.startExperiment();
          if (ok) {
            this.busy = true;
            this.busyText = "批量实验运行中…";
            ok = await this.waitExperiment();
            this.busy = false;
            this.busyText = "";
          }
        }
        if (ok) this.demoStep = step + 1;
        // 五步走完后自动转为自由探索，避免键盘或误点「下一步」重置当前工作
        if (ok && step === 5) this.guided = false;
        if (ok) this.$nextTick(() => this.scrollToDemo(step));
      },

      scrollToDemo(step) {
        const targets = { 1: "#stageCard", 2: "#stageCard", 3: "#tabsCard", 4: "#analysisPanel", 5: "#tabsCard" };
        const target = document.querySelector(targets[step]);
        if (!target) return;
        target.scrollIntoView({ behavior: "smooth", block: step === 4 ? "center" : "start" });
      },

      onKeydown(event) {
        if (this.modeModal) {
          if (event.key === "Escape") this.modeModal = false;
          return;
        }
        if (event.key === "Escape") {
          if (this.lightbox.show) {
            this.closeLightbox();
          } else if (this.infoMethod) {
            this.infoMethod = null;
          } else if (this.presentation) {
            this.exitPresentation();
          }
          return;
        }
        if (!this.presentation || !this.guided) return;
        // 灯箱或原理弹窗打开时不响应演示翻页
        if (this.lightbox.show || this.infoMethod) return;
        if (event.key === "ArrowRight" || event.key === "Enter") {
          const tag = event.target && event.target.tagName;
          const demoButton = event.target && event.target.closest && event.target.closest(".demo-next");
          if (!demoButton && ["INPUT", "SELECT", "TEXTAREA", "BUTTON"].indexOf(tag) >= 0) return;
          event.preventDefault();
          this.nextStep();
        }
      }
    }
  });

  app.mount("#app");
})();
