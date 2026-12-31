// RUN: enzymexlamlir-opt %s -split-input-file -verify-diagnostics

func.func @full_q(%arg0: tensor<8x4xf32>) -> tensor<8x8xf32> {
    // expected-error @+1 {{requires `Q` to have shape [..., m, min(m, n)] and the element type of `input`}}
    %0:3 = enzymexla.linalg.qr %arg0 : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<4x4xf32>, tensor<i32>)
    return %0#0 : tensor<8x8xf32>
}

// -----

func.func @unsliced_r(%arg0: tensor<8x4xf32>) -> tensor<8x4xf32> {
    // expected-error @+1 {{requires `R` to have shape [..., min(m, n), n] and the element type of `input`}}
    %0:3 = enzymexla.linalg.qr %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>, tensor<i32>)
    return %0#1 : tensor<8x4xf32>
}

// -----

func.func @mismatched_info(%arg0: tensor<3x8x4xf32>) -> tensor<i32> {
    // expected-error @+1 {{requires `info` to have the batch dimensions of `input`}}
    %0:3 = enzymexla.linalg.qr %arg0 : (tensor<3x8x4xf32>) -> (tensor<3x8x4xf32>, tensor<3x4x4xf32>, tensor<i32>)
    return %0#2 : tensor<i32>
}

// -----

func.func @geqrf_matrix_tau(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
    // expected-error @+1 {{requires `tau` to have shape [..., min(m, n)] and the element type of `input`}}
    %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>)
    return %0#1 : tensor<4x4xf32>
}

// -----

func.func @geqrf_long_tau(%arg0: tensor<4x8xf32>) -> tensor<8xf32> {
    // expected-error @+1 {{requires `tau` to have shape [..., min(m, n)] and the element type of `input`}}
    %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<8xf32>, tensor<i32>)
    return %0#1 : tensor<8xf32>
}

// -----

func.func @geqrf_mismatched_output(%arg0: tensor<8x4xf32>) -> tensor<4x4xf32> {
    // expected-error @+1 {{requires `output` to have the shape and element type of `input`}}
    %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<8x4xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<i32>)
    return %0#0 : tensor<4x4xf32>
}

// -----

func.func @geqrf_mismatched_info(%arg0: tensor<3x8x4xf32>) -> tensor<i32> {
    // expected-error @+1 {{requires `info` to have the batch dimensions of `input`}}
    %0:3 = enzymexla.lapack.geqrf %arg0 : (tensor<3x8x4xf32>) -> (tensor<3x8x4xf32>, tensor<3x4xf32>, tensor<i32>)
    return %0#2 : tensor<i32>
}
