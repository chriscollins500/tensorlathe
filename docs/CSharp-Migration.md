# C# migration for the Windows preview

Rebuild C# callers against the updated Converter.Core assembly. CLI arguments, REST and MCP format names, enum ordinals and saved JSON stay stable. Use TargetFormatNames.TryParse for external names, WireName() for display or persistence, and ConverterJson.Options for JSON.

## TargetFormat

| External name and former member | C# member |
| --- | --- |
| Q8_0 | GgufQ80 |
| Q6_K | GgufQ6K |
| Q5_K | GgufQ5K |
| Q4_K | GgufQ4K |
| Q3_K | GgufQ3K |
| Q2_K | GgufQ2K |
| IQ4_NL | GgufIQ4NL |
| IQ4_XS | GgufIQ4XS |
| IQ3_S | GgufIQ3S |
| IQ2_S | GgufIQ2S |
| IQ2_XS | GgufIQ2XS |
| IQ2_XXS | GgufIQ2XXS |
| Q3_K_M | GgufQ3KM |
| Q4_K_M | GgufQ4KM |
| Q5_K_M | GgufQ5KM |
| Q4_0 | GgufQ40 |
| Q4_1 | GgufQ41 |
| Q5_0 | GgufQ50 |
| Q5_1 | GgufQ51 |
| Q2_K_S | GgufQ2KS |
| Q3_K_S | GgufQ3KS |
| Q3_K_L | GgufQ3KL |
| Q4_K_S | GgufQ4KS |
| Q5_K_S | GgufQ5KS |
| IQ1_S | GgufIQ1S |
| IQ1_M | GgufIQ1M |
| IQ2_M | GgufIQ2M |
| IQ3_XXS | GgufIQ3XXS |
| IQ3_XS | GgufIQ3XS |
| IQ3_M | GgufIQ3M |
| Q1_0 | GgufQ10 |
| Q2_0 | GgufQ20 |
| TQ1_0 | GgufTQ10 |
| TQ2_0 | GgufTQ20 |
| Int8 | Int8Tensorwise |

## Cancellation

Pass the token last or name the arguments after the first positional argument. For example, use ConversionEngine.Run(request, token: cancellation) with the same cancellation token as before. Preserve any existing authorizeRead callback.

| Method | Updated parameter order |
| --- | --- |
| ComfyCoverage.VerifyExportLoad | export, authorizeRead, token |
| ComfyCoverage.VerifyModelLoad | source, expectedSha256, authorizeRead, token |
| ComfyCoverage.Query | source, authorizeRead, token |
| ConvRotRefinement.Apply | baselineDirectory, patch, destination, progress, authorizeRead, fullPrecisionMatmul, token |
| ConversionEngine.ReviewTuning | path, probesPerRecipe, authorizeRead, token |
| ConversionEngine.Plan | request, authorizeRead, token |
| ConversionEngine.Run | request, resume, progress, authorizeRead, token |
| ConversionEngine.Verify | export, authorizeRead, token |
| OnlineModelDownloader.MergeLocal | source, destination, progress, authorizeRead, token |
| OnlineModelDownloader.MatchLocalFile | url, fileId, source, authorizeRead, token |
| RuntimeEvaluator.Run | export, baseModel, device, progress, authorizeRead, selection, gpuFit, save, token |
| TinyVaePair.Verify | export, authorizeRead, token |
| TinyVaePair.Plan | request, authorizeRead, token |
| TinyVaePair.Run | request, progress, authorizeRead, authorizeWrite, recover, token |
