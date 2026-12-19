// PyO3 bindings — exposes bobine to Python as `bobine._native`.

use pyo3::prelude::*;

use crate::config::{
    ConverterConfig, Device, FormulaBackend, ImageMode, MathOpts, ModelOpts, ModelPrecision,
    ModelQuantization, OcrModelTier, Precision, ProviderOpts, RenderHealthOpts, RenderOpts,
    RoutingMode, RoutingOpts, TableBackend, TextOpts,
};
use crate::converter::{HybridConverter, ProgressHooks};

#[pyclass(eq, eq_int, from_py_object, name = "ImageMode")]
#[derive(Clone, PartialEq)]
pub enum PyImageMode {
    Link,
    EmbedBase64,
}

impl From<PyImageMode> for ImageMode {
    fn from(py: PyImageMode) -> Self {
        match py {
            PyImageMode::Link => ImageMode::Link,
            PyImageMode::EmbedBase64 => ImageMode::EmbedBase64,
        }
    }
}

impl From<ImageMode> for PyImageMode {
    fn from(r: ImageMode) -> Self {
        match r {
            ImageMode::Link => PyImageMode::Link,
            ImageMode::EmbedBase64 => PyImageMode::EmbedBase64,
        }
    }
}

#[pyclass(eq, eq_int, from_py_object, name = "RoutingMode")]
#[derive(Clone, PartialEq)]
pub enum PyRoutingMode {
    Never,
    Auto,
    Surgical,
    Always,
}

impl From<PyRoutingMode> for RoutingMode {
    fn from(py: PyRoutingMode) -> Self {
        match py {
            PyRoutingMode::Never => RoutingMode::Never,
            PyRoutingMode::Auto => RoutingMode::Auto,
            PyRoutingMode::Surgical => RoutingMode::Surgical,
            PyRoutingMode::Always => RoutingMode::Always,
        }
    }
}

impl From<RoutingMode> for PyRoutingMode {
    fn from(r: RoutingMode) -> Self {
        match r {
            RoutingMode::Never => PyRoutingMode::Never,
            RoutingMode::Auto => PyRoutingMode::Auto,
            RoutingMode::Surgical => PyRoutingMode::Surgical,
            RoutingMode::Always => PyRoutingMode::Always,
        }
    }
}

#[pyclass(eq, eq_int, from_py_object, name = "FormulaBackend")]
#[derive(Clone, PartialEq)]
pub enum PyFormulaBackend {
    TexTeller,
}

#[pyclass(eq, eq_int, from_py_object, name = "ModelPrecision")]
#[derive(Clone, PartialEq)]
pub enum PyModelPrecision {
    Fp32,
    Fp16,
}

/// Formula-recognizer weight selection: `Fp32` (accurate, default) or
/// `Int8` (compact memory footprint, minor typographic drift possible).
#[pyclass(eq, eq_int, from_py_object, name = "ModelQuantization")]
#[derive(Clone, PartialEq)]
pub enum PyModelQuantization {
    Fp32,
    Int8,
}

/// PP-OCRv6 tier: `Small` (default, ~31 MB) or `Medium` (opt-in, ~139 MB).
#[pyclass(eq, eq_int, from_py_object, name = "OcrModelTier")]
#[derive(Clone, PartialEq)]
pub enum PyOcrModelTier {
    Small,
    Medium,
}

impl From<PyOcrModelTier> for OcrModelTier {
    fn from(v: PyOcrModelTier) -> Self {
        match v {
            PyOcrModelTier::Small => OcrModelTier::Small,
            PyOcrModelTier::Medium => OcrModelTier::Medium,
        }
    }
}

impl From<OcrModelTier> for PyOcrModelTier {
    fn from(v: OcrModelTier) -> Self {
        match v {
            OcrModelTier::Small => PyOcrModelTier::Small,
            OcrModelTier::Medium => PyOcrModelTier::Medium,
        }
    }
}

#[pyclass(eq, eq_int, from_py_object, name = "TableBackend")]
#[derive(Clone, PartialEq)]
pub enum PyTableBackend {
    Slanet,
    Potatr,
    Auto,
}

impl From<PyTableBackend> for TableBackend {
    fn from(v: PyTableBackend) -> Self {
        match v {
            PyTableBackend::Slanet => TableBackend::Slanet,
            PyTableBackend::Potatr => TableBackend::Potatr,
            PyTableBackend::Auto => TableBackend::Auto,
        }
    }
}

impl From<TableBackend> for PyTableBackend {
    fn from(v: TableBackend) -> Self {
        match v {
            TableBackend::Slanet => PyTableBackend::Slanet,
            TableBackend::Potatr => PyTableBackend::Potatr,
            TableBackend::Auto => PyTableBackend::Auto,
        }
    }
}

#[pyclass(from_py_object, name = "ConverterConfig")]
#[derive(Clone)]
pub struct PyConverterConfig {
    inner: ConverterConfig,
}

#[pymethods]
impl PyConverterConfig {
    #[new]
    #[pyo3(signature = (
        extract_images = true,
        append_unreferenced_images = true,
        use_onnx = true,
        routing_mode = PyRoutingMode::Auto,
        _formula_backend = PyFormulaBackend::TexTeller,
        model_precision = PyModelPrecision::Fp32,
        model_quantization = PyModelQuantization::Fp32,
        render_dpi = 300u32,
        formula_dpi = 200u32,
        detect_headings = true,
        convert_html_tables = true,
        structured_tables = true,
        min_figure_area_pts = 100.0f64,
        image_output_dir = "assets".to_string(),
        image_mode = PyImageMode::Link,
        max_embed_bytes = 4194304usize,
        preserve_layout = false,
        detect_code_blocks = true,
        promote_headings = true,
        promote_title = true,
        min_formula_math_chars = 5usize,
        formula_inline_max_width_pts = 220.0f64,
        formula_pad_pts = 4.0f64,
        formula_layout_fallback = false,
        sanitize_ocr = true,
        math_char_threshold = 30usize,
        scanned_text_threshold = 50usize,
        render_gate_enabled = true,
        render_gate_min_layer_words = 30usize,
        render_gate_min_jaccard = 0.35f32,
        render_gate_salvage_inline_math = false,
        ocr_lang = "en".to_string(),
        table_backend = PyTableBackend::Slanet,
        potatr_node_threshold = 0.8f32,
        potatr_edge_threshold = 0.5f32,
        potatr_suppress_iou = 0.5f32,
        potatr_min_text_fill = 0.2f32,
        device = None,
        precision = None,
        ort_providers = None,
        encoder_ort_providers = None,
        decoder_ort_providers = None,
        layout_ort_providers = None,
        ocr_ort_providers = None,
        table_ort_providers = None,
        potatr_ort_providers = None,
        prefer_structured_math = true,
        allow_embedded_sources = true,
        prefer_embedded_jats = false,
        max_embedded_bytes = 16777216usize,
        max_struct_nodes = 10000usize,
        validate_math = false,
        emit_provenance_comments = false,
        max_formula_attachment_bytes = 1048576usize,
        document_timeout_secs = None,
        ocr_cache_max_entries = 32usize,
        ocr_cache_max_bytes = 8388608usize,
        ocr_model_tier = PyOcrModelTier::Small,
    ))]
    #[allow(clippy::too_many_arguments)] // Flat Python constructor mirrors ConverterConfig's fields.
    fn new(
        extract_images: bool,
        append_unreferenced_images: bool,
        use_onnx: bool,
        routing_mode: PyRoutingMode,
        _formula_backend: PyFormulaBackend,
        model_precision: PyModelPrecision,
        model_quantization: PyModelQuantization,
        render_dpi: u32,
        formula_dpi: u32,
        detect_headings: bool,
        convert_html_tables: bool,
        structured_tables: bool,
        min_figure_area_pts: f64,
        image_output_dir: String,
        image_mode: PyImageMode,
        max_embed_bytes: usize,
        preserve_layout: bool,
        detect_code_blocks: bool,
        promote_headings: bool,
        promote_title: bool,
        min_formula_math_chars: usize,
        formula_inline_max_width_pts: f64,
        formula_pad_pts: f64,
        formula_layout_fallback: bool,
        sanitize_ocr: bool,
        math_char_threshold: usize,
        scanned_text_threshold: usize,
        render_gate_enabled: bool,
        render_gate_min_layer_words: usize,
        render_gate_min_jaccard: f32,
        render_gate_salvage_inline_math: bool,
        ocr_lang: String,
        table_backend: PyTableBackend,
        potatr_node_threshold: f32,
        potatr_edge_threshold: f32,
        potatr_suppress_iou: f32,
        potatr_min_text_fill: f32,
        device: Option<&str>,
        precision: Option<&str>,
        ort_providers: Option<Vec<String>>,
        encoder_ort_providers: Option<Vec<String>>,
        decoder_ort_providers: Option<Vec<String>>,
        layout_ort_providers: Option<Vec<String>>,
        ocr_ort_providers: Option<Vec<String>>,
        table_ort_providers: Option<Vec<String>>,
        potatr_ort_providers: Option<Vec<String>>,
        prefer_structured_math: bool,
        allow_embedded_sources: bool,
        prefer_embedded_jats: bool,
        max_embedded_bytes: usize,
        max_struct_nodes: usize,
        validate_math: bool,
        emit_provenance_comments: bool,
        max_formula_attachment_bytes: usize,
        document_timeout_secs: Option<f64>,
        ocr_cache_max_entries: usize,
        ocr_cache_max_bytes: usize,
        ocr_model_tier: PyOcrModelTier,
    ) -> PyResult<Self> {
        // Execution-provider selection is resolved at runtime against the
        // loaded ONNX Runtime library (ORT_DYLIB_PATH). Requesting an
        // accelerator that the library lacks degrades gracefully to CPU.
        let ort_providers = ort_providers.unwrap_or_else(|| vec!["cpu".to_string()]);

        // The shared vocabulary: parsed here so a bad word fails at
        // construction, naming the accepted set.
        let device = match device {
            Some(word) => Device::parse(word).map_err(pyo3::exceptions::PyValueError::new_err)?,
            None => Device::Auto,
        };
        let precision = match precision {
            Some(word) => {
                Precision::parse(word).map_err(pyo3::exceptions::PyValueError::new_err)?
            }
            None => Precision::Auto,
        };

        let inner = ConverterConfig {
            routing: RoutingOpts {
                use_onnx,
                routing_mode: routing_mode.into(),
            },
            runtime: crate::config::RuntimeOpts {
                device,
                precision,
                document_timeout_secs,
            },
            models: ModelOpts {
                formula_backend: FormulaBackend::TexTeller,
                model_precision: match model_precision {
                    PyModelPrecision::Fp32 => ModelPrecision::Fp32,
                    PyModelPrecision::Fp16 => ModelPrecision::Fp16,
                },
                model_quantization: match model_quantization {
                    PyModelQuantization::Fp32 => ModelQuantization::Fp32,
                    PyModelQuantization::Int8 => ModelQuantization::Int8,
                },
                ocr_model_tier: ocr_model_tier.into(),
                ocr_lang,
                table_backend: table_backend.into(),
                potatr_node_threshold,
                potatr_edge_threshold,
                potatr_suppress_iou,
                potatr_min_text_fill,
                ocr_cache_max_entries,
                ocr_cache_max_bytes,
            },
            providers: ProviderOpts {
                ort_providers,
                encoder_ort_providers,
                decoder_ort_providers,
                layout_ort_providers,
                ocr_ort_providers,
                table_ort_providers,
                potatr_ort_providers,
            },
            render: RenderOpts {
                extract_images,
                append_unreferenced_images,
                render_dpi,
                formula_dpi,
                min_figure_area_pts,
                image_output_dir,
                image_mode: image_mode.into(),
                max_embed_bytes,
                preserve_layout,
            },
            text: TextOpts {
                detect_headings,
                convert_html_tables,
                structured_tables,
                detect_code_blocks,
                promote_headings,
                promote_title,
                min_formula_math_chars,
                formula_inline_max_width_pts,
                formula_pad_pts,
                formula_layout_fallback,
                sanitize_ocr,
                math_char_threshold,
                scanned_text_threshold,
            },
            health: RenderHealthOpts {
                render_gate_enabled,
                render_gate_min_layer_words,
                render_gate_min_jaccard,
                render_gate_salvage_inline_math,
            },
            math: MathOpts {
                prefer_structured_math,
                allow_embedded_sources,
                prefer_embedded_jats,
                max_embedded_bytes,
                max_formula_attachment_bytes,
                max_struct_nodes,
                validate_math,
                emit_provenance_comments,
            },
        };
        inner
            .validate()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyConverterConfig { inner })
    }

    #[getter]
    fn extract_images(&self) -> bool {
        self.inner.render.extract_images
    }
    #[getter]
    fn image_mode(&self) -> PyImageMode {
        self.inner.render.image_mode.into()
    }
    #[getter]
    fn max_embed_bytes(&self) -> usize {
        self.inner.render.max_embed_bytes
    }
    #[getter]
    fn preserve_layout(&self) -> bool {
        self.inner.render.preserve_layout
    }
    #[getter]
    fn routing_mode(&self) -> PyRoutingMode {
        self.inner.routing.routing_mode.into()
    }
    #[getter]
    fn ocr_lang(&self) -> String {
        self.inner.models.ocr_lang.clone()
    }
    #[getter]
    fn ocr_model_tier(&self) -> PyOcrModelTier {
        self.inner.models.ocr_model_tier.into()
    }
    /// Where each pass runs (`auto` / `cpu` / `cuda`).
    #[getter]
    fn device(&self) -> &'static str {
        self.inner.runtime.device.as_str()
    }
    /// The precision word that was asked for (`auto` / `fp32` / `fp16` / `int8`).
    #[getter]
    fn precision(&self) -> &'static str {
        self.inner.runtime.precision.as_str()
    }
    /// Wall-clock budget for one PDF run, in seconds (`None` = no limit).
    ///
    /// A run that passes it stops at the next page boundary and reports
    /// `"partial_success"` with one `"timeout"` issue, like a cancelled run
    /// stops — but a caller's `should_continue` cancellation still wins and
    /// still reports `"cancelled"`. Checked between pages only, so one slow
    /// page can overrun it; non-PDF formats convert in one step and are not
    /// interrupted.
    #[getter]
    fn document_timeout_secs(&self) -> Option<f64> {
        self.inner.runtime.document_timeout_secs
    }
    /// The TexTeller precision the vocabulary resolves to (legacy name,
    /// kept so existing callers keep working).
    #[getter]
    fn model_precision(&self) -> PyModelPrecision {
        match self.inner.formula_variant().0 {
            ModelPrecision::Fp32 => PyModelPrecision::Fp32,
            ModelPrecision::Fp16 => PyModelPrecision::Fp16,
        }
    }
    #[getter]
    fn model_quantization(&self) -> PyModelQuantization {
        match self.inner.formula_variant().1 {
            ModelQuantization::Fp32 => PyModelQuantization::Fp32,
            ModelQuantization::Int8 => PyModelQuantization::Int8,
        }
    }
    #[getter]
    fn ort_providers(&self) -> Vec<String> {
        self.inner.providers.ort_providers.clone()
    }
    #[getter]
    fn encoder_ort_providers(&self) -> Option<Vec<String>> {
        self.inner.providers.encoder_ort_providers.clone()
    }
    #[getter]
    fn decoder_ort_providers(&self) -> Option<Vec<String>> {
        self.inner.providers.decoder_ort_providers.clone()
    }
    #[getter]
    fn layout_ort_providers(&self) -> Option<Vec<String>> {
        self.inner.providers.layout_ort_providers.clone()
    }
    #[getter]
    fn ocr_ort_providers(&self) -> Option<Vec<String>> {
        self.inner.providers.ocr_ort_providers.clone()
    }
    #[getter]
    fn table_ort_providers(&self) -> Option<Vec<String>> {
        self.inner.providers.table_ort_providers.clone()
    }
    #[getter]
    fn potatr_ort_providers(&self) -> Option<Vec<String>> {
        self.inner.providers.potatr_ort_providers.clone()
    }
    #[getter]
    fn table_backend(&self) -> PyTableBackend {
        self.inner.models.table_backend.into()
    }
    #[getter]
    fn potatr_node_threshold(&self) -> f32 {
        self.inner.models.potatr_node_threshold
    }
    #[getter]
    fn potatr_edge_threshold(&self) -> f32 {
        self.inner.models.potatr_edge_threshold
    }
    #[getter]
    fn potatr_suppress_iou(&self) -> f32 {
        self.inner.models.potatr_suppress_iou
    }
    #[getter]
    fn potatr_min_text_fill(&self) -> f32 {
        self.inner.models.potatr_min_text_fill
    }
    #[getter]
    fn ocr_cache_max_entries(&self) -> usize {
        self.inner.models.ocr_cache_max_entries
    }
    #[getter]
    fn ocr_cache_max_bytes(&self) -> usize {
        self.inner.models.ocr_cache_max_bytes
    }
    #[getter]
    fn sanitize_ocr(&self) -> bool {
        self.inner.text.sanitize_ocr
    }
    #[getter]
    fn prefer_structured_math(&self) -> bool {
        self.inner.math.prefer_structured_math
    }
    #[getter]
    fn allow_embedded_sources(&self) -> bool {
        self.inner.math.allow_embedded_sources
    }

    #[getter]
    fn prefer_embedded_jats(&self) -> bool {
        self.inner.math.prefer_embedded_jats
    }
    #[getter]
    fn max_embedded_bytes(&self) -> usize {
        self.inner.math.max_embedded_bytes
    }
    #[getter]
    fn max_formula_attachment_bytes(&self) -> usize {
        self.inner.math.max_formula_attachment_bytes
    }
    #[getter]
    fn max_struct_nodes(&self) -> usize {
        self.inner.math.max_struct_nodes
    }
    #[getter]
    fn validate_math(&self) -> bool {
        self.inner.math.validate_math
    }
    #[getter]
    fn emit_provenance_comments(&self) -> bool {
        self.inner.math.emit_provenance_comments
    }
    #[getter]
    fn render_gate_enabled(&self) -> bool {
        self.inner.health.render_gate_enabled
    }
    #[getter]
    fn render_gate_min_layer_words(&self) -> usize {
        self.inner.health.render_gate_min_layer_words
    }
    #[getter]
    fn render_gate_min_jaccard(&self) -> f32 {
        self.inner.health.render_gate_min_jaccard
    }
    #[getter]
    fn render_gate_salvage_inline_math(&self) -> bool {
        self.inner.health.render_gate_salvage_inline_math
    }
    fn __repr__(&self) -> String {
        format!(
            "ConverterConfig(routing={:?}, precision={:?})",
            self.inner.routing.routing_mode, self.inner.models.model_precision
        )
    }
}

#[pyclass(name = "HybridConverter")]
pub struct PyHybridConverter {
    inner: HybridConverter,
}

#[pymethods]
impl PyHybridConverter {
    #[new]
    fn new(config: &PyConverterConfig, cache_dir: &str) -> PyResult<Self> {
        let inner = HybridConverter::new(config.inner.clone(), std::path::Path::new(cache_dir));
        Ok(PyHybridConverter { inner })
    }

    /// What this converter will do, per pass (0.9 vocabulary).
    ///
    /// Answerable before the first conversion: `device_requested` /
    /// `precision_requested` are the words the caller used, `landed` is
    /// `false`, and an auto-CUDA slot reports `providers = None` with its
    /// policy — probing CUDA would load the runtime just to describe a
    /// future load. Once a pass has opened, its `providers` list is the one
    /// the session was opened with.
    fn describe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let report = self.inner.runtime_report();
        let out = pyo3::types::PyDict::new(py);
        out.set_item("device_requested", report.device_requested)?;
        out.set_item("precision_requested", report.precision_requested)?;
        let passes = pyo3::types::PyDict::new(py);
        for (slot, pass) in &report.passes {
            let d = pyo3::types::PyDict::new(py);
            d.set_item("providers", pass.providers.as_deref())?;
            d.set_item("policy", pass.policy)?;
            d.set_item("precision", pass.precision)?;
            d.set_item("landed", pass.landed)?;
            passes.set_item(*slot, d)?;
        }
        out.set_item("passes", passes)?;
        Ok(out)
    }

    /// Counts and warnings from the most recent PDF conversion.
    fn math_source_report<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let report = self.inner.math_source_report();
        let out = pyo3::types::PyDict::new(py);
        out.set_item("tagged_spans", report.tagged_spans)?;
        out.set_item("associated_file_spans", report.associated_file_spans)?;
        out.set_item("embedded_source_spans", report.embedded_source_spans)?;
        out.set_item("ocr_spans", report.ocr_spans)?;
        out.set_item("text_layer_spans", report.text_layer_spans)?;
        out.set_item("alt_only_spans", report.alt_only_spans)?;
        out.set_item(
            "pages_with_structured_math",
            report.pages_with_structured_math,
        )?;
        out.set_item("suppressed_ocr_spans", report.suppressed_ocr_spans)?;
        out.set_item("validation_failed", report.validation_failed)?;
        out.set_item("validation_repaired", report.validation_repaired)?;
        out.set_item("validation_skipped", report.validation_skipped)?;
        out.set_item("warnings", &report.warnings)?;
        Ok(out)
    }

    /// Render-health gate counters for the last conversion run.
    ///
    /// Keys: `pages_checked`, `pages_fired`, `math_spans_suppressed`,
    /// `math_spans_salvaged`. Reset at the start of every run.
    fn gate_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let stats = self.inner.gate_stats();
        let out = pyo3::types::PyDict::new(py);
        out.set_item("pages_checked", stats.pages_checked)?;
        out.set_item("pages_fired", stats.pages_fired)?;
        out.set_item("math_spans_suppressed", stats.math_spans_suppressed)?;
        out.set_item("math_spans_salvaged", stats.math_spans_salvaged)?;
        Ok(out)
    }

    /// What the last conversion run did: status, page counters, issues,
    /// per-stage timings.
    ///
    /// `status` is `"success"`, `"partial_success"` or `"cancelled"`; `pages_*`
    /// are ints; `issues` is a list of `{"page", "kind", "message"}` where
    /// `kind` is `"model_fallback"`, `"structured_math_unreadable"`,
    /// `"image_extraction"`, `"cancelled"` or `"timeout"`; `stage_timings` is a list of
    /// `{"stage", "seconds", "calls"}`, one entry per page stage that ran,
    /// summed over the run and in the order the stages first ran (empty when
    /// no stage ran: the fast path, text, an attached JATS document). A
    /// non-PDF run reports `"success"` with zero pages.
    ///
    /// `convert_document()` returns these keys beside `"markdown"`.
    fn last_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        report_dict(py, self.inner.last_report())
    }

    /// Convert one document and return the selected outputs plus the run's
    /// report (0.11.0; `outputs` selects the exporters).
    ///
    /// `outputs` selects which keys beside the report are returned:
    /// `"markdown"` (the default when `outputs` is None), `"ir"` (the
    /// `bobine-ir` JSON document as a dict) and `"chunks"` (a list of chunk
    /// dicts). The report always holds `status`, page counters, `issues` and
    /// `stage_timings` for the same run. Passing `outputs=("markdown",)`
    /// keeps the call cheap: JSON and chunk exporters do not run. Stricter
    /// guards than `convert()`: a closed converter, a missing source or one
    /// over the size limit raises, and `work_dir` is created if missing.
    /// Same progress hooks. Raises the way the other convert methods do.
    #[pyo3(signature = (path, work_dir, should_continue=None, on_page=None, on_phase=None, outputs=None))]
    #[allow(clippy::too_many_arguments)] // PyO3 injects `py` plus the Python-visible arguments.
    fn convert_document<'py>(
        &mut self,
        py: Python<'py>,
        path: &str,
        work_dir: &str,
        should_continue: Option<Bound<'py, PyAny>>,
        on_page: Option<Bound<'py, PyAny>>,
        on_phase: Option<Bound<'py, PyAny>>,
        outputs: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let selection = parse_outputs(outputs.as_ref())?;
        let cbs = PyCallbacks {
            lint: None,
            should_continue,
            on_page,
            on_phase,
        };
        let hooks = hooks_from(&cbs);
        let out = self
            .inner
            .convert_document(
                std::path::Path::new(path),
                std::path::Path::new(work_dir),
                &hooks,
            )
            .map_err(to_py_err)?;
        document_dict(py, &out, &selection)
    }

    #[pyo3(signature = (input, work_dir, on_phase=None))]
    fn convert<'py>(
        &mut self,
        py: Python<'py>,
        input: &str,
        work_dir: &str,
        on_phase: Option<Bound<'py, PyAny>>,
    ) -> PyResult<String> {
        let _ = py;
        let cbs = PyCallbacks {
            lint: None,
            should_continue: None,
            on_page: None,
            on_phase,
        };
        let hooks = hooks_from(&cbs);
        self.inner
            .convert_with_hooks(
                std::path::Path::new(input),
                std::path::Path::new(work_dir),
                &hooks,
            )
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Convert an in-memory document (0.11.0).
    ///
    /// `name` is the extension hint and the `<stem>.md` name JATS stages under
    /// `work_dir`; JATS and text convert from bytes today, every other format
    /// raises (pass a path). Same size limit and phase events as the file
    /// routes.
    #[pyo3(signature = (name, data, work_dir, on_phase=None))]
    fn convert_bytes<'py>(
        &mut self,
        py: Python<'py>,
        name: &str,
        data: &Bound<'py, pyo3::types::PyBytes>,
        work_dir: &str,
        on_phase: Option<Bound<'py, PyAny>>,
    ) -> PyResult<String> {
        let _ = py;
        let cbs = PyCallbacks {
            lint: None,
            should_continue: None,
            on_page: None,
            on_phase,
        };
        let hooks = hooks_from(&cbs);
        self.inner
            .convert_bytes(
                name,
                data.as_bytes(),
                std::path::Path::new(work_dir),
                &hooks,
            )
            .map_err(to_py_err)
    }

    #[pyo3(signature = (path, work_dir, on_phase=None))]
    fn convert_pdf<'py>(
        &mut self,
        py: Python<'py>,
        path: &str,
        work_dir: &str,
        on_phase: Option<Bound<'py, PyAny>>,
    ) -> PyResult<String> {
        let _ = py;
        let cbs = PyCallbacks {
            lint: None,
            should_continue: None,
            on_page: None,
            on_phase,
        };
        let hooks = hooks_from(&cbs);
        self.inner
            .convert_pdf_with(
                std::path::Path::new(path),
                std::path::Path::new(work_dir),
                &hooks,
            )
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    fn recognize_formula(&mut self, image_path: &str) -> PyResult<Option<String>> {
        self.inner
            .engine
            .recognize_formula(std::path::Path::new(image_path))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    fn convert_jats(&self, path: &str, work_dir: &str) -> PyResult<PyJatsDocument> {
        let inner = self
            .inner
            .convert_jats(std::path::Path::new(path), std::path::Path::new(work_dir))
            .map_err(to_py_err)?;
        Ok(PyJatsDocument { inner })
    }

    /// Full ingestion on this converter (0.9, plan B4).
    ///
    /// Same pipeline as `bobine.ingest_document`, on the sessions this
    /// object already has open: three files through one converter build the
    /// layout/OCR models once. One document at a time — a concurrent call
    /// raises PyO3's borrow error rather than corrupting state, and every
    /// caller in the stack serialises (okfgraph's lock, the host's
    /// per-settings lock).
    #[pyo3(signature = (path, output_dir, lint_callback=None, should_continue=None, on_page=None, on_phase=None))]
    #[allow(clippy::too_many_arguments)] // PyO3 injects `py` plus the Python-visible arguments.
    fn ingest_document<'py>(
        &mut self,
        py: Python<'py>,
        path: &str,
        output_dir: &str,
        lint_callback: Option<Bound<'py, PyAny>>,
        should_continue: Option<Bound<'py, PyAny>>,
        on_page: Option<Bound<'py, PyAny>>,
        on_phase: Option<Bound<'py, PyAny>>,
    ) -> PyResult<PyConvertedDocument> {
        let _ = py;
        let cbs = PyCallbacks {
            lint: lint_callback,
            should_continue,
            on_page,
            on_phase,
        };
        let lint = lint_from(&cbs);
        let hooks = hooks_from(&cbs);
        let doc = self
            .inner
            .ingest_document(
                std::path::Path::new(path),
                std::path::Path::new(output_dir),
                lint.as_deref(),
                &hooks,
            )
            .map_err(to_py_err)?;
        Ok(PyConvertedDocument { inner: doc })
    }

    /// Release the ONNX sessions this converter holds.
    ///
    /// Idempotent. Afterwards the converter refuses work — construct a new
    /// one (a closed converter is not silently rebuilt, so a caller always
    /// knows whether it paid a reload). Dropping the object releases them
    /// too; this is the deterministic way to say so.
    fn close(&mut self) {
        self.inner.close();
    }

    /// Whether `close()` has been called.
    fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<Bound<'_, PyAny>>,
        _exc: Option<Bound<'_, PyAny>>,
        _tb: Option<Bound<'_, PyAny>>,
    ) -> bool {
        self.inner.close();
        false
    }

    fn __repr__(&self) -> String {
        "HybridConverter(...)".into()
    }
}

#[pyfunction]
#[pyo3(signature = (path, config, work_dir, cache_dir, on_phase=None))]
fn convert_to_markdown<'py>(
    py: Python<'py>,
    path: &str,
    config: &PyConverterConfig,
    work_dir: &str,
    cache_dir: &str,
    on_phase: Option<Bound<'py, PyAny>>,
) -> PyResult<String> {
    let _ = py;
    let cbs = PyCallbacks {
        lint: None,
        should_continue: None,
        on_page: None,
        on_phase,
    };
    let hooks = hooks_from(&cbs);
    let mut converter = HybridConverter::new(config.inner.clone(), std::path::Path::new(cache_dir));
    converter
        .convert_with_hooks(
            std::path::Path::new(path),
            std::path::Path::new(work_dir),
            &hooks,
        )
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
}

// -- JATS layer -------------------------------------------------------------

use crate::jats::JatsDocument;

#[pyclass(name = "JatsDocument")]
pub struct PyJatsDocument {
    inner: JatsDocument,
}

#[pymethods]
impl PyJatsDocument {
    #[getter]
    fn md_path(&self) -> String {
        self.inner.md_path.display().to_string()
    }
    #[getter]
    fn title(&self) -> String {
        self.inner.title.clone()
    }
    #[getter]
    fn n_formulas(&self) -> usize {
        self.inner.n_formulas
    }
    #[getter]
    fn n_figures(&self) -> usize {
        self.inner.n_figures
    }
    #[getter]
    fn n_tables(&self) -> usize {
        self.inner.n_tables
    }
    fn __repr__(&self) -> String {
        format!(
            "JatsDocument(title={:?}, formulas={}, figures={}, tables={})",
            self.inner.title, self.inner.n_formulas, self.inner.n_figures, self.inner.n_tables
        )
    }
}

/// Which parser a file gets (0.11.0).
///
/// The same decision `convert()` makes: content first (`%PDF-` magic, ZIP or
/// OLE2 container, JATS `<article>` root), extension as the tie-breaker. The
/// snake_case names are `pdf`, `docx`, `xlsx`, `pptx`, `doc`, `xls`, `ppt`,
/// `jats`, `text`. Raises on a binary file or an unnamed container.
#[pyfunction(name = "detect_format")]
fn detect_format_py(path: &str) -> PyResult<String> {
    let format =
        crate::format::InputFormat::detect(std::path::Path::new(path)).map_err(to_py_err)?;
    Ok(format.as_str().to_string())
}

/// JATS XML (publisher full text) -> Markdown. Formulas via MathML,
/// figures as `![alt](href)` links, real tables as GFM. No ONNX needed;
/// `config` is accepted for forward compatibility (no knobs read yet).
#[pyfunction]
#[pyo3(signature = (path, work_dir, config=None))]
fn convert_jats(
    path: &str,
    work_dir: &str,
    config: Option<&PyConverterConfig>,
) -> PyResult<PyJatsDocument> {
    let cfg = config.map(|c| c.inner.clone()).unwrap_or_default();
    let default_cache;
    let cache_dir: &std::path::Path = {
        default_cache = hf_hub::resolve_cache_dir();
        default_cache.as_path()
    };
    let converter = HybridConverter::new(cfg, cache_dir);
    let inner = converter
        .convert_jats(std::path::Path::new(path), std::path::Path::new(work_dir))
        .map_err(to_py_err)?;
    Ok(PyJatsDocument { inner })
}

// -- pipeline layer ---------------------------------------------------------

use crate::pipeline::{self, ConvertedDocument, LintOutcome};

#[pyclass(name = "ConvertedDocument")]
pub struct PyConvertedDocument {
    inner: ConvertedDocument,
}

#[pymethods]
impl PyConvertedDocument {
    #[getter]
    fn md_path(&self) -> String {
        self.inner.md_path.display().to_string()
    }
    #[getter]
    fn md_text(&self) -> String {
        self.inner.md_text.clone()
    }
    #[getter]
    fn image_dir(&self) -> String {
        self.inner.image_dir.display().to_string()
    }
    #[getter]
    fn image_count(&self) -> usize {
        self.inner.image_count
    }
    #[getter]
    fn page_count(&self) -> usize {
        self.inner.page_count
    }
    #[getter]
    fn data_files(&self) -> Vec<String> {
        self.inner
            .data_files
            .iter()
            .map(|p| p.display().to_string())
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "ConvertedDocument(md_path={}, pages={}, images={})",
            self.inner.md_path.display(),
            self.inner.page_count,
            self.inner.image_count
        )
    }
}

fn to_py_err(e: crate::error::BobineError) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(e.to_string())
}

/// Which optional exporter outputs a Python `convert_document` call asked for.
#[derive(Default)]
struct OutputSelection {
    markdown: bool,
    ir: bool,
    chunks: bool,
}

/// Parse the `outputs` keyword: None means `("markdown",)`; a single string
/// or a sequence of names selects any of `markdown`, `ir`, `chunks`.
fn parse_outputs(outputs: Option<&Bound<'_, pyo3::types::PyAny>>) -> PyResult<OutputSelection> {
    let Some(obj) = outputs else {
        return Ok(OutputSelection {
            markdown: true,
            ..Default::default()
        });
    };
    let names: Vec<String> = if let Ok(name) = obj.extract::<String>() {
        vec![name]
    } else {
        obj.extract().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(
                "outputs must be a name or sequence of names from 'markdown', 'ir', 'chunks'",
            )
        })?
    };
    let mut selection = OutputSelection::default();
    for name in names {
        match name.as_str() {
            "markdown" => selection.markdown = true,
            "ir" => selection.ir = true,
            "chunks" => selection.chunks = true,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown output '{other}'; expected 'markdown', 'ir' or 'chunks'"
                )));
            }
        }
    }
    Ok(selection)
}

/// Convert a [`serde_json::Value`] into native Python dicts, lists and scalars.
fn json_to_py<'py>(
    py: Python<'py>,
    value: &serde_json::Value,
) -> PyResult<Bound<'py, pyo3::types::PyAny>> {
    use pyo3::IntoPyObjectExt;
    use serde_json::Value;
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(flag) => flag.into_bound_py_any(py)?,
        Value::Number(number) => {
            if let Some(int) = number.as_i64() {
                int.into_bound_py_any(py)?
            } else if let Some(uint) = number.as_u64() {
                uint.into_bound_py_any(py)?
            } else {
                number.as_f64().unwrap_or(0.0).into_bound_py_any(py)?
            }
        }
        Value::String(text) => text.into_bound_py_any(py)?,
        Value::Array(items) => {
            let list = pyo3::types::PyList::empty(py);
            for item in items {
                list.append(json_to_py(py, item)?)?;
            }
            list.into_any()
        }
        Value::Object(map) => {
            let dict = pyo3::types::PyDict::new(py);
            for (key, val) in map {
                dict.set_item(key, json_to_py(py, val)?)?;
            }
            dict.into_any()
        }
    })
}

/// Build the `convert_document` return dict: report keys always, plus the
/// selected markdown, IR JSON document and/or chunks.
fn document_dict<'py>(
    py: Python<'py>,
    out: &crate::report::ConvertedOutput,
    selection: &OutputSelection,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let dict = report_dict(py, &out.report)?;
    if selection.markdown {
        dict.set_item("markdown", &out.markdown)?;
    }
    if selection.ir {
        let value = crate::export::json::to_json(&out.ir);
        dict.set_item("ir", json_to_py(py, &value)?)?;
    }
    if selection.chunks {
        let chunks =
            crate::export::chunks::to_chunks(&out.ir, &crate::export::chunks::ChunkOpts::default());
        let value = serde_json::to_value(&chunks)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        dict.set_item("chunks", json_to_py(py, &value)?)?;
    }
    Ok(dict)
}

/// One [`ConversionReport`](crate::report::ConversionReport) as the dict
/// `last_report()` and `convert_document()` hand out.
///
/// Shared by both so the keys cannot drift: `status` (snake_case word),
/// `pages_total`, `pages_done`, `pages_fast`, `pages_surgical`,
/// `pages_full_structure`, `issues` (list of `{page, kind, message}`) and
/// `stage_timings` (list of `{stage, seconds, calls}`).
fn report_dict<'py>(
    py: Python<'py>,
    report: &crate::report::ConversionReport,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let out = pyo3::types::PyDict::new(py);
    out.set_item("status", report.status.as_str())?;
    out.set_item("pages_total", report.pages_total)?;
    out.set_item("pages_done", report.pages_done)?;
    out.set_item("pages_fast", report.pages_fast)?;
    out.set_item("pages_surgical", report.pages_surgical)?;
    out.set_item("pages_full_structure", report.pages_full_structure)?;
    let mut issues: Vec<Bound<'py, pyo3::types::PyDict>> = Vec::with_capacity(report.issues.len());
    for issue in &report.issues {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("page", issue.page)?;
        d.set_item("kind", issue.kind.as_str())?;
        d.set_item("message", &issue.message)?;
        issues.push(d);
    }
    out.set_item("issues", pyo3::types::PyList::new(py, issues)?)?;
    let mut stage_timings: Vec<Bound<'py, pyo3::types::PyDict>> =
        Vec::with_capacity(report.stage_timings.len());
    for timing in &report.stage_timings {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("stage", timing.stage.as_str())?;
        d.set_item("seconds", timing.seconds)?;
        d.set_item("calls", timing.calls)?;
        stage_timings.push(d);
    }
    out.set_item(
        "stage_timings",
        pyo3::types::PyList::new(py, stage_timings)?,
    )?;
    Ok(out)
}

// -- Excel export -----------------------------------------------------------

use crate::excel::ExcelDocument;

#[pyclass(name = "ExcelDocument")]
pub struct PyExcelDocument {
    inner: ExcelDocument,
}

#[pymethods]
impl PyExcelDocument {
    #[getter]
    fn markdown(&self) -> String {
        self.inner.markdown.clone()
    }
    #[getter]
    fn sheet_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyList>> {
        let names: Vec<&str> = self.inner.sheets.iter().map(|s| s.name.as_str()).collect();
        pyo3::types::PyList::new(py, names)
    }
    #[getter]
    fn csv_by_sheet<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let dict = pyo3::types::PyDict::new(py);
        for (name, csv_text) in crate::excel::sheets_to_csv(&self.inner) {
            dict.set_item(name, csv_text)?;
        }
        Ok(dict)
    }
    #[getter]
    fn json(&self) -> String {
        serde_json::to_string(&crate::excel::excel_to_json(&self.inner))
            .unwrap_or_else(|_| "{}".to_string())
    }
    fn __repr__(&self) -> String {
        format!("ExcelDocument(sheets={})", self.inner.sheets.len())
    }
}

#[pyfunction]
fn convert_excel(path: &str) -> PyResult<PyExcelDocument> {
    let inner = crate::excel::convert_excel(std::path::Path::new(path)).map_err(to_py_err)?;
    Ok(PyExcelDocument { inner })
}

/// Wrap optional Python callables into pipeline hooks.
struct PyCallbacks<'py> {
    lint: Option<Bound<'py, PyAny>>,
    should_continue: Option<Bound<'py, PyAny>>,
    on_page: Option<Bound<'py, PyAny>>,
    on_phase: Option<Bound<'py, PyAny>>,
}

/// The lint hook: a Python callable returning `None` or `(fixed, content)`.
fn lint_from<'a>(cbs: &PyCallbacks<'a>) -> Option<Box<crate::pipeline::LintFn<'a>>> {
    cbs.lint.as_ref().map(|f| {
        let f = f.clone();
        let boxed: Box<crate::pipeline::LintFn<'a>> = Box::new(move |md: &str| {
            let res = f
                .call1((md,))
                .map_err(|e| crate::error::BobineError::Other(e.to_string()))?;
            if res.is_none() {
                return Ok(LintOutcome::default());
            }
            let tuple: (bool, String) = res.extract().map_err(|e| {
                crate::error::BobineError::Other(format!(
                    "lint callback must return None or (fixed, content): {e}"
                ))
            })?;
            Ok(LintOutcome {
                fixed: tuple.0,
                content: tuple.1,
            })
        });
        boxed
    })
}

/// The progress hooks: a per-page callback, a `should_continue` gate and the
/// coarse phase callback, called as `on_phase(phase, event)` with the
/// snake_case names (`"load_models"` / `"source"` / `"pages"` / `"assemble"`
/// and `"started"` / `"completed"`).
fn hooks_from<'a>(cbs: &PyCallbacks<'a>) -> ProgressHooks<'a> {
    let mut hooks = ProgressHooks::new();
    if let Some(f) = &cbs.should_continue {
        let f = f.clone();
        hooks = hooks.with_should_continue(move || {
            f.call0().and_then(|b| b.extract::<bool>()).unwrap_or(true)
        });
    }
    if let Some(f) = &cbs.on_page {
        let f = f.clone();
        hooks = hooks.with_on_page(move |i: usize, n: usize| {
            let _ = f.call1((i, n));
        });
    }
    if let Some(f) = &cbs.on_phase {
        let f = f.clone();
        hooks = hooks.with_on_phase(
            move |phase: crate::progress::Phase, event: crate::progress::PhaseEvent| {
                let _ = f.call1((phase.as_str(), event.as_str()));
            },
        );
    }
    hooks
}

#[pyfunction]
#[pyo3(signature = (path, output_dir, config=None, lint_callback=None, should_continue=None, on_page=None, cache_dir=None, on_phase=None))]
#[allow(clippy::too_many_arguments)] // PyO3 injects `py` plus the Python-visible arguments.
fn ingest_document<'py>(
    py: Python<'py>,
    path: &str,
    output_dir: &str,
    config: Option<&PyConverterConfig>,
    lint_callback: Option<Bound<'py, PyAny>>,
    should_continue: Option<Bound<'py, PyAny>>,
    on_page: Option<Bound<'py, PyAny>>,
    cache_dir: Option<&str>,
    on_phase: Option<Bound<'py, PyAny>>,
) -> PyResult<PyConvertedDocument> {
    let _ = py;
    let cbs = PyCallbacks {
        lint: lint_callback,
        should_continue,
        on_page,
        on_phase,
    };

    let owned_lint = lint_from(&cbs);
    let hooks = hooks_from(&cbs);
    // Hub-cache alignment: None resolves the standard hub cache (no more
    // <output>/.cache sidecar); pass a dir to pin models elsewhere.
    let default_cache;
    let cache_opt: Option<&std::path::Path> = match cache_dir {
        Some(d) => Some(std::path::Path::new(d)),
        None => {
            default_cache = hf_hub::resolve_cache_dir();
            Some(default_cache.as_path())
        }
    };
    let doc = pipeline::ingest_document(
        std::path::Path::new(path),
        std::path::Path::new(output_dir),
        config.map(|c| &c.inner),
        owned_lint.as_ref().map(|f| f as &crate::pipeline::LintFn),
        &hooks,
        cache_opt,
    )
    .map_err(to_py_err)?;
    Ok(PyConvertedDocument { inner: doc })
}

/// One document -> the selected outputs plus the run's report (0.11.0).
///
/// The module-level `HybridConverter.convert_document`: build a converter
/// from `config` (default when omitted), convert `path` into `work_dir`, and
/// hand back the report keys (`status`, `pages_total`, `pages_done`,
/// `pages_fast`, `pages_surgical`, `pages_full_structure`, `issues`,
/// `stage_timings`) beside the selected `outputs`: `"markdown"` (default
/// when None), `"ir"` (the `bobine-ir` JSON document as a dict) and
/// `"chunks"` (list of chunk dicts). `cache_dir=None` resolves the standard
/// hub cache; the same 256 MiB input limit and progress hooks as the other
/// convert functions apply.
#[pyfunction]
#[pyo3(signature = (path, work_dir, config=None, cache_dir=None, should_continue=None, on_page=None, on_phase=None, outputs=None))]
#[allow(clippy::too_many_arguments)] // PyO3 injects `py` plus the Python-visible arguments.
fn convert_document<'py>(
    py: Python<'py>,
    path: &str,
    work_dir: &str,
    config: Option<&PyConverterConfig>,
    cache_dir: Option<&str>,
    should_continue: Option<Bound<'py, PyAny>>,
    on_page: Option<Bound<'py, PyAny>>,
    on_phase: Option<Bound<'py, PyAny>>,
    outputs: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let selection = parse_outputs(outputs.as_ref())?;
    let cbs = PyCallbacks {
        lint: None,
        should_continue,
        on_page,
        on_phase,
    };
    let hooks = hooks_from(&cbs);
    let cfg = config.map(|c| c.inner.clone()).unwrap_or_default();
    let default_cache;
    let cache: &std::path::Path = match cache_dir {
        Some(d) => std::path::Path::new(d),
        None => {
            default_cache = hf_hub::resolve_cache_dir();
            default_cache.as_path()
        }
    };
    let mut converter = HybridConverter::new(cfg, cache);
    let out = converter
        .convert_document(
            std::path::Path::new(path),
            std::path::Path::new(work_dir),
            &hooks,
        )
        .map_err(to_py_err)?;
    document_dict(py, &out, &selection)
}

/// Offline converter-model cache status (hub-cache alignment): one report
/// dict per family — TexTeller (default variant), layout, OCR (det+rec),
/// SLANet-plus — through embroider's shared surface. Same keys as
/// okfgraph's `model_info` (`model_id, repo, precision, cache_dir,
/// files, cached, snapshot_path, disk_usage_bytes`); `precision` is None
/// (converter lookups have no tier). `cache_dir=None` resolves the
/// standard hub cache. Raises nothing for missing files.
#[pyfunction]
#[pyo3(signature = (cache_dir=None,))]
fn model_status<'py>(
    py: Python<'py>,
    cache_dir: Option<&str>,
) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
    use crate::engine::OnnxEngine;

    let default_cache;
    let dir: &std::path::Path = match cache_dir {
        Some(d) => std::path::Path::new(d),
        None => {
            default_cache = hf_hub::resolve_cache_dir();
            &default_cache
        }
    };
    // Default config: the status covers the default TexTeller variant;
    // configured pipelines read OnnxEngine::model_status instead.
    let engine = OnnxEngine::new(&ConverterConfig::default(), dir);
    let reps = engine.model_status().map_err(to_py_err)?;
    let mut out = Vec::with_capacity(reps.len());
    for r in &reps {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("model_id", &r.model_id)?;
        d.set_item("repo", &r.repo)?;
        d.set_item("precision", r.precision.map(|p| p.as_str()))?;
        d.set_item("cache_dir", r.cache_dir.display().to_string())?;
        let files = pyo3::types::PyDict::new(py);
        for (name, path) in &r.files {
            files.set_item(name, path.as_ref().map(|p| p.display().to_string()))?;
        }
        d.set_item("files", files)?;
        d.set_item("cached", r.cached)?;
        d.set_item(
            "snapshot_path",
            r.snapshot_path.as_ref().map(|p| p.display().to_string()),
        )?;
        d.set_item("disk_usage_bytes", r.disk_usage_bytes)?;
        out.push(d);
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (source_dir, output_dir, config=None, lint_callback=None))]
fn convert_directory(
    py: Python<'_>,
    source_dir: &str,
    output_dir: &str,
    config: Option<&PyConverterConfig>,
    lint_callback: Option<Bound<'_, PyAny>>,
) -> PyResult<Vec<PyConvertedDocument>> {
    let _ = py;
    let lint_fn = lint_callback.map(|f| {
        move |md: &str| -> crate::error::Result<LintOutcome> {
            let res = f
                .call1((md,))
                .map_err(|e| crate::error::BobineError::Other(e.to_string()))?;
            if res.is_none() {
                return Ok(LintOutcome::default());
            }
            let tuple: (bool, String) = res.extract().map_err(|e| {
                crate::error::BobineError::Other(format!(
                    "lint callback must return None or (fixed, content): {e}"
                ))
            })?;
            Ok(LintOutcome {
                fixed: tuple.0,
                content: tuple.1,
            })
        }
    });

    let docs = pipeline::convert_directory(
        std::path::Path::new(source_dir),
        std::path::Path::new(output_dir),
        config.map(|c| &c.inner),
        lint_fn.as_ref().map(|f| f as &crate::pipeline::LintFn),
    )
    .map_err(to_py_err)?;
    Ok(docs
        .into_iter()
        .map(|inner| PyConvertedDocument { inner })
        .collect())
}

/// Locate the ONNX Runtime library once and mirror the choice into
/// Python's own environment.
///
/// The search and the CUDA-DLL preparation live in Rust
/// ([`crate::runtime::bootstrap`] over embroider's locator). This binding
/// adds the two things that need the interpreter: *hints* (`sys.path`, so
/// user site, `PYTHONPATH` and editable installs count) and the
/// `os.environ` mirror — a C-level `setenv` from Rust is invisible to
/// `os.environ`, and Python code and child processes read that.
///
/// Returns `{"dylib", "source", "version", "set_by", "cuda_dirs"}`. Never
/// imports `onnxruntime`; never raises for a missing runtime (that is
/// data: `dylib=None`, `source="os"`).
#[cfg(feature = "extension-module")]
#[pyfunction(name = "bootstrap_runtime")]
#[pyo3(signature = (hints=None))]
fn bootstrap_runtime_py<'py>(
    py: Python<'py>,
    hints: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let hints = collect_hints(hints);
    let report = crate::runtime::bootstrap(&hints);
    if report.source != "env"
        && let Some(dylib) = report.dylib.as_deref()
    {
        let os = py.import("os")?;
        os.getattr("environ")?.set_item("ORT_DYLIB_PATH", dylib)?;
        // Windows: let the GPU build resolve the CUDA provider DLLs
        // that sit beside the runtime.
        if let Ok(add) = os.getattr("add_dll_directory")
            && let Some(parent) = std::path::Path::new(dylib).parent()
        {
            let _ = add.call1((parent.to_string_lossy().into_owned(),));
        }
    }
    report_to_py(py, report)
}

/// The runtime decision bobine made at import (`bobine.runtime_info()`).
#[cfg(feature = "extension-module")]
#[pyfunction(name = "runtime_info")]
fn runtime_info_py(py: Python<'_>) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
    report_to_py(py, crate::runtime::report())
}

/// `sys.path` entries that are strings; anything else is ignored.
#[cfg(feature = "extension-module")]
fn collect_hints(hints: Option<Bound<'_, PyAny>>) -> Vec<String> {
    let Some(hints) = hints else {
        return Vec::new();
    };
    let Ok(items) = hints.try_iter() else {
        return Vec::new();
    };
    items
        .filter_map(|item| item.ok()?.extract::<String>().ok())
        .collect()
}

#[cfg(feature = "extension-module")]
fn report_to_py<'py>(
    py: Python<'py>,
    report: &crate::runtime::RuntimeReport,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let out = pyo3::types::PyDict::new(py);
    out.set_item("dylib", report.dylib.as_deref())?;
    out.set_item("source", &report.source)?;
    out.set_item("version", report.version.as_deref())?;
    out.set_item("set_by", report.set_by)?;
    out.set_item("cuda_dirs", &report.cuda_dirs)?;
    Ok(out)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRoutingMode>()?;
    m.add_class::<PyImageMode>()?;
    m.add_class::<PyFormulaBackend>()?;
    m.add_class::<PyTableBackend>()?;
    m.add_class::<PyModelPrecision>()?;
    m.add_class::<PyModelQuantization>()?;
    m.add_class::<PyOcrModelTier>()?;
    m.add_class::<PyConverterConfig>()?;
    m.add_class::<PyHybridConverter>()?;
    m.add_function(wrap_pyfunction!(convert_to_markdown, m)?)?;
    m.add_function(wrap_pyfunction!(convert_document, m)?)?;
    m.add_class::<PyConvertedDocument>()?;
    m.add_class::<PyExcelDocument>()?;
    m.add_function(wrap_pyfunction!(convert_excel, m)?)?;
    m.add_function(wrap_pyfunction!(convert_jats, m)?)?;
    m.add_function(wrap_pyfunction!(detect_format_py, m)?)?;
    m.add_class::<PyJatsDocument>()?;
    m.add_function(wrap_pyfunction!(ingest_document, m)?)?;
    m.add_function(wrap_pyfunction!(convert_directory, m)?)?;
    m.add_function(wrap_pyfunction!(model_status, m)?)?;
    m.add("DEVICES", pyo3::types::PyTuple::new(m.py(), Device::ALL)?)?;
    m.add(
        "MAX_INPUT_FILE_BYTES",
        crate::input_limits::MAX_INPUT_FILE_BYTES,
    )?;
    m.add(
        "PRECISIONS",
        pyo3::types::PyTuple::new(m.py(), Precision::ALL)?,
    )?;
    m.add_function(wrap_pyfunction!(bootstrap_runtime_py, m)?)?;
    m.add_function(wrap_pyfunction!(runtime_info_py, m)?)?;
    Ok(())
}
