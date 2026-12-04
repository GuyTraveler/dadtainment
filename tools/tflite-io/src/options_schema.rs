// Generated from TensorFlow Lite's schema.fbs (Apache-2.0), by way of the
// flatc Python bindings in ai-edge-litert 2.3.0: every BuiltinOptions and
// BuiltinOptions2 table with its field slots, kinds and defaults.

use crate::options::{FieldDef, Kind::*, TableDef};

const fn t(
    union: u8,
    code: u8,
    name: &'static str,
    num_fields: u16,
    fields: &'static [FieldDef],
) -> TableDef {
    TableDef {
        union,
        code,
        name,
        num_fields,
        fields,
    }
}

const fn f(slot: u16, kind: crate::options::Kind, default: f64, name: &'static str) -> FieldDef {
    FieldDef {
        slot,
        kind,
        default,
        name,
    }
}

#[rustfmt::skip]
pub static OPTIONS: &[TableDef] = &[
    t(1, 1, "Conv2DOptions", 7, &[
        f(0, I8, 0.0, "padding"),
        f(1, I32, 0.0, "stride_w"),
        f(2, I32, 0.0, "stride_h"),
        f(3, I8, 0.0, "fused_activation_function"),
        f(4, I32, 1.0, "dilation_w_factor"),
        f(5, I32, 1.0, "dilation_h_factor"),
        f(6, I8, 0.0, "quantized_bias_type"),
    ]),
    t(1, 2, "DepthwiseConv2DOptions", 7, &[
        f(0, I8, 0.0, "padding"),
        f(1, I32, 0.0, "stride_w"),
        f(2, I32, 0.0, "stride_h"),
        f(3, I32, 0.0, "depth_multiplier"),
        f(4, I8, 0.0, "fused_activation_function"),
        f(5, I32, 1.0, "dilation_w_factor"),
        f(6, I32, 1.0, "dilation_h_factor"),
    ]),
    t(1, 3, "ConcatEmbeddingsOptions", 3, &[
        f(0, I32, 0.0, "num_channels"),
        f(1, Vec(4), 0.0, "num_columns_per_channel"),
        f(2, Vec(4), 0.0, "embedding_dim_per_channel"),
    ]),
    t(1, 4, "LSHProjectionOptions", 1, &[
        f(0, I8, 0.0, "type"),
    ]),
    t(1, 5, "Pool2DOptions", 6, &[
        f(0, I8, 0.0, "padding"),
        f(1, I32, 0.0, "stride_w"),
        f(2, I32, 0.0, "stride_h"),
        f(3, I32, 0.0, "filter_width"),
        f(4, I32, 0.0, "filter_height"),
        f(5, I8, 0.0, "fused_activation_function"),
    ]),
    t(1, 6, "SVDFOptions", 3, &[
        f(0, I32, 0.0, "rank"),
        f(1, I8, 0.0, "fused_activation_function"),
        f(2, Bool, 0.0, "asymmetric_quantize_inputs"),
    ]),
    t(1, 7, "RNNOptions", 2, &[
        f(0, I8, 0.0, "fused_activation_function"),
        f(1, Bool, 0.0, "asymmetric_quantize_inputs"),
    ]),
    t(1, 8, "FullyConnectedOptions", 6, &[
        f(0, I8, 0.0, "fused_activation_function"),
        f(1, I8, 0.0, "weights_format"),
        f(2, Bool, 0.0, "keep_num_dims"),
        f(3, Bool, 0.0, "asymmetric_quantize_inputs"),
        f(4, I8, 0.0, "quantized_bias_type"),
        f(5, Vec(1), 0.0, "quant_spec"),
    ]),
    t(1, 9, "SoftmaxOptions", 1, &[
        f(0, F32, 0.0, "beta"),
    ]),
    t(1, 10, "ConcatenationOptions", 2, &[
        f(0, I32, 0.0, "axis"),
        f(1, I8, 0.0, "fused_activation_function"),
    ]),
    t(1, 11, "AddOptions", 2, &[
        f(0, I8, 0.0, "fused_activation_function"),
        f(1, Bool, 1.0, "pot_scale_int16"),
    ]),
    t(1, 12, "L2NormOptions", 1, &[
        f(0, I8, 0.0, "fused_activation_function"),
    ]),
    t(1, 13, "LocalResponseNormalizationOptions", 4, &[
        f(0, I32, 0.0, "radius"),
        f(1, F32, 0.0, "bias"),
        f(2, F32, 0.0, "alpha"),
        f(3, F32, 0.0, "beta"),
    ]),
    t(1, 14, "LSTMOptions", 5, &[
        f(0, I8, 0.0, "fused_activation_function"),
        f(1, F32, 0.0, "cell_clip"),
        f(2, F32, 0.0, "proj_clip"),
        f(3, I8, 0.0, "kernel_type"),
        f(4, Bool, 0.0, "asymmetric_quantize_inputs"),
    ]),
    t(1, 15, "ResizeBilinearOptions", 4, &[
        f(2, Bool, 0.0, "align_corners"),
        f(3, Bool, 0.0, "half_pixel_centers"),
    ]),
    t(1, 16, "CallOptions", 1, &[
        f(0, U32, 0.0, "subgraph"),
    ]),
    t(1, 17, "ReshapeOptions", 1, &[
        f(0, Vec(4), 0.0, "new_shape"),
    ]),
    t(1, 18, "SkipGramOptions", 3, &[
        f(0, I32, 0.0, "ngram_size"),
        f(1, I32, 0.0, "max_skip_size"),
        f(2, Bool, 0.0, "include_all_ngrams"),
    ]),
    t(1, 19, "SpaceToDepthOptions", 1, &[
        f(0, I32, 0.0, "block_size"),
    ]),
    t(1, 20, "EmbeddingLookupSparseOptions", 1, &[
        f(0, I8, 0.0, "combiner"),
    ]),
    t(1, 21, "MulOptions", 1, &[
        f(0, I8, 0.0, "fused_activation_function"),
    ]),
    t(1, 22, "PadOptions", 0, &[
    ]),
    t(1, 23, "GatherOptions", 2, &[
        f(0, I32, 0.0, "axis"),
        f(1, I32, 0.0, "batch_dims"),
    ]),
    t(1, 24, "BatchToSpaceNDOptions", 0, &[
    ]),
    t(1, 25, "SpaceToBatchNDOptions", 0, &[
    ]),
    t(1, 26, "TransposeOptions", 0, &[
    ]),
    t(1, 27, "ReducerOptions", 1, &[
        f(0, Bool, 0.0, "keep_dims"),
    ]),
    t(1, 28, "SubOptions", 2, &[
        f(0, I8, 0.0, "fused_activation_function"),
        f(1, Bool, 1.0, "pot_scale_int16"),
    ]),
    t(1, 29, "DivOptions", 1, &[
        f(0, I8, 0.0, "fused_activation_function"),
    ]),
    t(1, 30, "SqueezeOptions", 1, &[
        f(0, Vec(4), 0.0, "squeeze_dims"),
    ]),
    t(1, 31, "SequenceRNNOptions", 3, &[
        f(0, Bool, 0.0, "time_major"),
        f(1, I8, 0.0, "fused_activation_function"),
        f(2, Bool, 0.0, "asymmetric_quantize_inputs"),
    ]),
    t(1, 32, "StridedSliceOptions", 6, &[
        f(0, I32, 0.0, "begin_mask"),
        f(1, I32, 0.0, "end_mask"),
        f(2, I32, 0.0, "ellipsis_mask"),
        f(3, I32, 0.0, "new_axis_mask"),
        f(4, I32, 0.0, "shrink_axis_mask"),
        f(5, Bool, 0.0, "offset"),
    ]),
    t(1, 33, "ExpOptions", 0, &[
    ]),
    t(1, 34, "TopKV2Options", 0, &[
    ]),
    t(1, 35, "SplitOptions", 1, &[
        f(0, I32, 0.0, "num_splits"),
    ]),
    t(1, 36, "LogSoftmaxOptions", 0, &[
    ]),
    t(1, 37, "CastOptions", 2, &[
        f(0, I8, 0.0, "in_data_type"),
        f(1, I8, 0.0, "out_data_type"),
    ]),
    t(1, 38, "DequantizeOptions", 0, &[
    ]),
    t(1, 39, "MaximumMinimumOptions", 0, &[
    ]),
    t(1, 40, "ArgMaxOptions", 1, &[
        f(0, I8, 0.0, "output_type"),
    ]),
    t(1, 41, "LessOptions", 0, &[
    ]),
    t(1, 42, "NegOptions", 0, &[
    ]),
    t(1, 43, "PadV2Options", 0, &[
    ]),
    t(1, 44, "GreaterOptions", 0, &[
    ]),
    t(1, 45, "GreaterEqualOptions", 0, &[
    ]),
    t(1, 46, "LessEqualOptions", 0, &[
    ]),
    t(1, 47, "SelectOptions", 0, &[
    ]),
    t(1, 48, "SliceOptions", 0, &[
    ]),
    t(1, 49, "TransposeConvOptions", 5, &[
        f(0, I8, 0.0, "padding"),
        f(1, I32, 0.0, "stride_w"),
        f(2, I32, 0.0, "stride_h"),
        f(3, I8, 0.0, "fused_activation_function"),
        f(4, I8, 0.0, "quantized_bias_type"),
    ]),
    t(1, 50, "SparseToDenseOptions", 1, &[
        f(0, Bool, 0.0, "validate_indices"),
    ]),
    t(1, 51, "TileOptions", 0, &[
    ]),
    t(1, 52, "ExpandDimsOptions", 0, &[
    ]),
    t(1, 53, "EqualOptions", 0, &[
    ]),
    t(1, 54, "NotEqualOptions", 0, &[
    ]),
    t(1, 55, "ShapeOptions", 1, &[
        f(0, I8, 0.0, "out_type"),
    ]),
    t(1, 56, "PowOptions", 0, &[
    ]),
    t(1, 57, "ArgMinOptions", 1, &[
        f(0, I8, 0.0, "output_type"),
    ]),
    t(1, 58, "FakeQuantOptions", 4, &[
        f(0, F32, 0.0, "min"),
        f(1, F32, 0.0, "max"),
        f(2, I32, 0.0, "num_bits"),
        f(3, Bool, 0.0, "narrow_range"),
    ]),
    t(1, 59, "PackOptions", 2, &[
        f(0, I32, 0.0, "values_count"),
        f(1, I32, 0.0, "axis"),
    ]),
    t(1, 60, "LogicalOrOptions", 0, &[
    ]),
    t(1, 61, "OneHotOptions", 1, &[
        f(0, I32, 0.0, "axis"),
    ]),
    t(1, 62, "LogicalAndOptions", 0, &[
    ]),
    t(1, 63, "LogicalNotOptions", 0, &[
    ]),
    t(1, 64, "UnpackOptions", 2, &[
        f(0, I32, 0.0, "num"),
        f(1, I32, 0.0, "axis"),
    ]),
    t(1, 65, "FloorDivOptions", 0, &[
    ]),
    t(1, 66, "SquareOptions", 0, &[
    ]),
    t(1, 67, "ZerosLikeOptions", 0, &[
    ]),
    t(1, 68, "FillOptions", 0, &[
    ]),
    t(1, 69, "BidirectionalSequenceLSTMOptions", 6, &[
        f(0, I8, 0.0, "fused_activation_function"),
        f(1, F32, 0.0, "cell_clip"),
        f(2, F32, 0.0, "proj_clip"),
        f(3, Bool, 0.0, "merge_outputs"),
        f(4, Bool, 1.0, "time_major"),
        f(5, Bool, 0.0, "asymmetric_quantize_inputs"),
    ]),
    t(1, 70, "BidirectionalSequenceRNNOptions", 4, &[
        f(0, Bool, 0.0, "time_major"),
        f(1, I8, 0.0, "fused_activation_function"),
        f(2, Bool, 0.0, "merge_outputs"),
        f(3, Bool, 0.0, "asymmetric_quantize_inputs"),
    ]),
    t(1, 71, "UnidirectionalSequenceLSTMOptions", 6, &[
        f(0, I8, 0.0, "fused_activation_function"),
        f(1, F32, 0.0, "cell_clip"),
        f(2, F32, 0.0, "proj_clip"),
        f(3, Bool, 0.0, "time_major"),
        f(4, Bool, 0.0, "asymmetric_quantize_inputs"),
        f(5, Bool, 0.0, "diagonal_recurrent_tensors"),
    ]),
    t(1, 72, "FloorModOptions", 0, &[
    ]),
    t(1, 73, "RangeOptions", 0, &[
    ]),
    t(1, 74, "ResizeNearestNeighborOptions", 2, &[
        f(0, Bool, 0.0, "align_corners"),
        f(1, Bool, 0.0, "half_pixel_centers"),
    ]),
    t(1, 75, "LeakyReluOptions", 1, &[
        f(0, F32, 0.0, "alpha"),
    ]),
    t(1, 76, "SquaredDifferenceOptions", 0, &[
    ]),
    t(1, 77, "MirrorPadOptions", 1, &[
        f(0, I8, 0.0, "mode"),
    ]),
    t(1, 78, "AbsOptions", 0, &[
    ]),
    t(1, 79, "SplitVOptions", 1, &[
        f(0, I32, 0.0, "num_splits"),
    ]),
    t(1, 80, "UniqueOptions", 1, &[
        f(0, I8, 2.0, "idx_out_type"),
    ]),
    t(1, 81, "ReverseV2Options", 0, &[
    ]),
    t(1, 82, "AddNOptions", 0, &[
    ]),
    t(1, 83, "GatherNdOptions", 0, &[
    ]),
    t(1, 84, "CosOptions", 0, &[
    ]),
    t(1, 85, "WhereOptions", 0, &[
    ]),
    t(1, 86, "RankOptions", 0, &[
    ]),
    t(1, 87, "ReverseSequenceOptions", 2, &[
        f(0, I32, 0.0, "seq_dim"),
        f(1, I32, 0.0, "batch_dim"),
    ]),
    t(1, 88, "MatrixDiagOptions", 0, &[
    ]),
    t(1, 89, "QuantizeOptions", 0, &[
    ]),
    t(1, 90, "MatrixSetDiagOptions", 0, &[
    ]),
    t(1, 91, "HardSwishOptions", 0, &[
    ]),
    t(1, 92, "IfOptions", 2, &[
        f(0, I32, 0.0, "then_subgraph_index"),
        f(1, I32, 0.0, "else_subgraph_index"),
    ]),
    t(1, 93, "WhileOptions", 2, &[
        f(0, I32, 0.0, "cond_subgraph_index"),
        f(1, I32, 0.0, "body_subgraph_index"),
    ]),
    t(1, 94, "DepthToSpaceOptions", 1, &[
        f(0, I32, 0.0, "block_size"),
    ]),
    t(1, 95, "NonMaxSuppressionV4Options", 0, &[
    ]),
    t(1, 96, "NonMaxSuppressionV5Options", 0, &[
    ]),
    t(1, 97, "ScatterNdOptions", 0, &[
    ]),
    t(1, 98, "SelectV2Options", 0, &[
    ]),
    t(1, 99, "DensifyOptions", 0, &[
    ]),
    t(1, 100, "SegmentSumOptions", 0, &[
    ]),
    t(1, 101, "BatchMatMulOptions", 3, &[
        f(0, Bool, 0.0, "adj_x"),
        f(1, Bool, 0.0, "adj_y"),
        f(2, Bool, 0.0, "asymmetric_quantize_inputs"),
    ]),
    t(1, 102, "CumsumOptions", 2, &[
        f(0, Bool, 0.0, "exclusive"),
        f(1, Bool, 0.0, "reverse"),
    ]),
    t(1, 103, "CallOnceOptions", 1, &[
        f(0, I32, 0.0, "init_subgraph_index"),
    ]),
    t(1, 104, "BroadcastToOptions", 0, &[
    ]),
    t(1, 105, "Rfft2dOptions", 0, &[
    ]),
    t(1, 106, "Conv3DOptions", 8, &[
        f(0, I8, 0.0, "padding"),
        f(1, I32, 0.0, "stride_d"),
        f(2, I32, 0.0, "stride_w"),
        f(3, I32, 0.0, "stride_h"),
        f(4, I8, 0.0, "fused_activation_function"),
        f(5, I32, 1.0, "dilation_d_factor"),
        f(6, I32, 1.0, "dilation_w_factor"),
        f(7, I32, 1.0, "dilation_h_factor"),
    ]),
    t(1, 107, "HashtableOptions", 3, &[
        f(0, I32, 0.0, "table_id"),
        f(1, I8, 0.0, "key_dtype"),
        f(2, I8, 0.0, "value_dtype"),
    ]),
    t(1, 108, "HashtableFindOptions", 0, &[
    ]),
    t(1, 109, "HashtableImportOptions", 0, &[
    ]),
    t(1, 110, "HashtableSizeOptions", 0, &[
    ]),
    t(1, 111, "VarHandleOptions", 2, &[
        f(0, Str, 0.0, "container"),
        f(1, Str, 0.0, "shared_name"),
    ]),
    t(1, 112, "ReadVariableOptions", 0, &[
    ]),
    t(1, 113, "AssignVariableOptions", 0, &[
    ]),
    t(1, 114, "RandomOptions", 2, &[
        f(0, I64, 0.0, "seed"),
        f(1, I64, 0.0, "seed2"),
    ]),
    t(1, 115, "BucketizeOptions", 1, &[
        f(0, Vec(4), 0.0, "boundaries"),
    ]),
    t(1, 116, "GeluOptions", 1, &[
        f(0, Bool, 0.0, "approximate"),
    ]),
    t(1, 117, "DynamicUpdateSliceOptions", 0, &[
    ]),
    t(1, 118, "UnsortedSegmentProdOptions", 0, &[
    ]),
    t(1, 119, "UnsortedSegmentMaxOptions", 0, &[
    ]),
    t(1, 120, "UnsortedSegmentMinOptions", 0, &[
    ]),
    t(1, 121, "UnsortedSegmentSumOptions", 0, &[
    ]),
    t(1, 122, "ATan2Options", 0, &[
    ]),
    t(1, 123, "SignOptions", 0, &[
    ]),
    t(1, 124, "BitcastOptions", 0, &[
    ]),
    t(1, 125, "BitwiseXorOptions", 0, &[
    ]),
    t(1, 126, "RightShiftOptions", 0, &[
    ]),
    t(2, 1, "StablehloConcatenateOptions", 1, &[
        f(0, I64, 0.0, "dimension"),
    ]),
    t(2, 2, "StablehloBroadcastInDimOptions", 1, &[
        f(0, Vec(8), 0.0, "broadcast_dimensions"),
    ]),
    t(2, 3, "StablehloSliceOptions", 3, &[
        f(0, Vec(8), 0.0, "start_indices"),
        f(1, Vec(8), 0.0, "limit_indices"),
        f(2, Vec(8), 0.0, "strides"),
    ]),
    t(2, 4, "StablehloConvolutionOptions", 17, &[
        f(0, Vec(8), 0.0, "window_strides"),
        f(1, Vec(8), 0.0, "padding"),
        f(2, Vec(8), 0.0, "lhs_dilation"),
        f(3, Vec(8), 0.0, "rhs_dilation"),
        f(4, Vec(1), 0.0, "window_reversal"),
        f(5, I64, 0.0, "input_batch_dimension"),
        f(6, I64, 0.0, "input_feature_dimension"),
        f(7, Vec(8), 0.0, "input_spatial_dimensions"),
        f(8, I64, 0.0, "kernel_input_feature_dimension"),
        f(9, I64, 0.0, "kernel_output_feature_dimension"),
        f(10, Vec(8), 0.0, "kernel_spatial_dimensions"),
        f(11, I64, 0.0, "output_batch_dimension"),
        f(12, I64, 0.0, "output_feature_dimension"),
        f(13, Vec(8), 0.0, "output_spatial_dimensions"),
        f(14, I64, 0.0, "feature_group_count"),
        f(15, I64, 0.0, "batch_group_count"),
        f(16, Vec(4), 0.0, "precision_config"),
    ]),
    t(2, 5, "StablehloCustomCallOptions", 6, &[
        f(0, Str, 0.0, "call_target_name"),
        f(1, Bool, 0.0, "has_side_effect"),
        f(2, Str, 0.0, "backend_config"),
        f(3, I32, 0.0, "api_version"),
        f(4, Vec(4), 0.0, "called_computations"),
        f(5, Vec(1), 0.0, "custom_attributes"),
    ]),
    t(2, 6, "StablehloReduceOptions", 2, &[
        f(0, Vec(8), 0.0, "dimensions"),
        f(1, I32, 0.0, "body_subgraph_index"),
    ]),
    t(2, 7, "StablehloScatterOptions", 7, &[
        f(0, Bool, 0.0, "indices_are_sorted"),
        f(1, Vec(8), 0.0, "update_window_dims"),
        f(2, Vec(8), 0.0, "inserted_window_dims"),
        f(3, Vec(8), 0.0, "scatter_dims_to_operand_dims"),
        f(4, I64, 0.0, "index_vector_dim"),
        f(5, Bool, 0.0, "unique_indices"),
        f(6, I32, 0.0, "update_computation_subgraph_index"),
    ]),
    t(2, 8, "StablehloCompareOptions", 2, &[
        f(0, U32, 0.0, "comparison_direction"),
        f(1, U32, 0.0, "compare_type"),
    ]),
    t(2, 9, "StablehloDynamicSliceOptions", 1, &[
        f(0, Vec(8), 0.0, "slice_sizes"),
    ]),
    t(2, 10, "StablehloPadOptions", 3, &[
        f(0, Vec(8), 0.0, "edge_padding_low"),
        f(1, Vec(8), 0.0, "edge_padding_high"),
        f(2, Vec(8), 0.0, "interior_padding"),
    ]),
    t(2, 11, "StablehloIotaOptions", 1, &[
        f(0, I64, 0.0, "iota_dimension"),
    ]),
    t(2, 12, "StablehloDotGeneralOptions", 5, &[
        f(0, Vec(8), 0.0, "lhs_batching_dimensions"),
        f(1, Vec(8), 0.0, "rhs_batching_dimensions"),
        f(2, Vec(8), 0.0, "lhs_contracting_dimensions"),
        f(3, Vec(8), 0.0, "rhs_contracting_dimensions"),
        f(4, Vec(4), 0.0, "precision_config"),
    ]),
    t(2, 13, "StablehloReduceWindowOptions", 6, &[
        f(0, Vec(8), 0.0, "window_dimensions"),
        f(1, Vec(8), 0.0, "window_strides"),
        f(2, Vec(8), 0.0, "base_dilations"),
        f(3, Vec(8), 0.0, "window_dilations"),
        f(4, Vec(8), 0.0, "padding"),
        f(5, I32, 0.0, "body_subgraph_index"),
    ]),
    t(2, 14, "StablehloSortOptions", 3, &[
        f(0, I64, 0.0, "dimension"),
        f(1, Bool, 0.0, "is_stable"),
        f(2, I32, 0.0, "comparator_subgraph_index"),
    ]),
    t(2, 15, "StablehloWhileOptions", 2, &[
        f(0, I32, 0.0, "cond_subgraph_index"),
        f(1, I32, 0.0, "body_subgraph_index"),
    ]),
    t(2, 16, "StablehloGatherOptions", 6, &[
        f(0, Vec(8), 0.0, "offset_dims"),
        f(1, Vec(8), 0.0, "collapsed_slice_dims"),
        f(2, Vec(8), 0.0, "start_index_map"),
        f(3, I64, 0.0, "index_vector_dim"),
        f(4, Vec(8), 0.0, "slice_sizes"),
        f(5, Bool, 0.0, "indices_are_sorted"),
    ]),
    t(2, 17, "StablehloTransposeOptions", 1, &[
        f(0, Vec(8), 0.0, "permutation"),
    ]),
    t(2, 18, "DilateOptions", 0, &[
    ]),
    t(2, 19, "StablehloRngBitGeneratorOptions", 1, &[
        f(0, I8, 0.0, "algorithm"),
    ]),
    t(2, 20, "ReduceWindowOptions", 1, &[
        f(0, I32, 0.0, "reduce_function"),
    ]),
    t(2, 21, "StableHLOCompositeOptions", 5, &[
        f(0, Str, 0.0, "name"),
        f(1, I32, 0.0, "decomposition_subgraph_index"),
        f(2, Vec(1), 0.0, "composite_attributes"),
        f(3, I8, 0.0, "composite_attributes_format"),
        f(4, I32, 0.0, "version"),
    ]),
    t(2, 22, "StablehloShiftLeftOptions", 0, &[
    ]),
    t(2, 23, "StablehloCaseOptions", 1, &[
        f(0, Vec(4), 0.0, "branch_subgraph_indices"),
    ]),
];
