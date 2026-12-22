internal static class FixtureValues
{
    internal static readonly string[] BFloat16 = ["bfloat16"];
    internal static readonly string[] WeightPair = ["a.weight", "b.weight"];
    internal static readonly int[] ScalarShape = [1];
    internal static readonly string[] Float16 = ["float16"];
    internal static readonly int[] SingleCell = [1, 1];
    internal static readonly string[] Float32 = ["float32"];
    internal static readonly string[] AllLayers = ["*"];
    internal static readonly string[] ProjectionNames = ["double_blocks.0.img_attn.qkv", "single_blocks.0.linear1"];
    internal static readonly string[] QuantizedSuffixes = [".weight", ".weight_scale"];
    internal static readonly int[] BoundaryWidths = [1, 31, 33, 63, 64, 65, 127, 128, 129, 1025];
    internal static readonly int[] Signs = [0, 0x8000];
    internal static readonly bool[] Fp8Variants = [false, true];
    internal static readonly string[] AceLabels = ["ace1.5", "ACE1.5"];
    internal static readonly string[] ClassicLabels = ["SD15", "SD20", "flux"];
    internal static readonly int[] SquareShape = [2, 2];
    internal static readonly string[] ProbeWeights = ["a.weight", "b.weight", "id.weight"];
    internal static readonly string[] IdentityWeight = ["id.weight"];
    internal static readonly bool[] Switches = [true, false];
    internal static readonly string[] AttentionModules = ["mlp", "self_attn", "cross_attn"];
}
