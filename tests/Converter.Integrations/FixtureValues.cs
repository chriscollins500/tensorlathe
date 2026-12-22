internal static class FixtureValues
{
    internal static readonly string[] ConversionRoutes = ["/v1/plan", "/v1/jobs/convert"];
    internal static readonly string[] Float16 = ["float16"];
    internal static readonly string[] SingleWeight = ["a.weight"];
    internal static readonly string[] AllLayers = ["*"];
    internal static readonly string[] ToolNames = ["capabilities", "browse", "inspect", "plan", "start", "verify", "compare_runtime",
        "import_legacy", "online", "online_match_local", "download", "merge_shards", "refine_convrot", "comfy_models",
        "comfy_load", "comfy_load_export", "job", "jobs", "pause", "resume",
        "plan_tiny_vae", "tiny_vae", "verify_tiny_vae"];
    internal static readonly int[] MatrixShape = [32, 256];
    internal static readonly int[] MatrixOffsets = [0, 32768];
    internal static readonly int[] ConvolutionShape = [16, 16, 3, 3];
    internal static readonly int[] ConvolutionOffsets = [32768, 41984];
    internal static readonly int[] BiasShape = [16];
    internal static readonly int[] BiasOffsets = [41984, 42048];
}
