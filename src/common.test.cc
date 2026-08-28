// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "common.h"

#include <limits>

#include "gtest/gtest.h"
#include "stim.h"

namespace tesseract_decoder {
namespace {

TEST(common, ErrorsStructFromDemInstruction) {
  // Test a pathological DEM error instruction
  stim::DetectorErrorModel dem("error(0.1) D0 ^  D0 D1  L0 L1 L1");
  stim::DemInstruction instruction = dem.instructions.at(0);
  common::Error ES(instruction);
  EXPECT_EQ(ES.symptom.detectors, std::vector<int>{1});
  EXPECT_EQ(ES.symptom.observables, std::vector<int>{0});
}

TEST(common, DemFromCountsHandlesZeroProbabilityErrors) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.1) D0
        error(0) D1
        error(0.2) D2
        detector(0, 0, 0) D0
        detector(0, 0, 0) D1
        detector(0, 0, 0) D2
      )DEM");

  std::vector<size_t> counts{1, 7, 4};
  size_t num_shots = 10;
  stim::DetectorErrorModel out_dem = common::dem_from_counts(dem, counts, num_shots);

  auto flat = out_dem.flattened();
  ASSERT_EQ(out_dem.count_errors(), 3);
  ASSERT_GE(flat.instructions.size(), 3);

  EXPECT_EQ(flat.instructions[0].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_NEAR(flat.instructions[0].arg_data[0], 0.1, 1e-9);
  EXPECT_EQ(flat.instructions[1].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_NEAR(flat.instructions[1].arg_data[0], 0.7, 1e-9);
  EXPECT_EQ(flat.instructions[2].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_NEAR(flat.instructions[2].arg_data[0], 0.4, 1e-9);

  std::vector<size_t> error_index_map;
  stim::DetectorErrorModel cleaned = common::remove_zero_probability_errors(dem, error_index_map);
  stim::DetectorErrorModel out_dem_cleaned =
      common::dem_from_counts(cleaned, std::vector<size_t>{1, 4}, num_shots);

  auto flat_cleaned = out_dem_cleaned.flattened();
  ASSERT_EQ(out_dem_cleaned.count_errors(), 2);
  ASSERT_GE(flat_cleaned.instructions.size(), 2);

  EXPECT_EQ(flat_cleaned.instructions[0].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_NEAR(flat_cleaned.instructions[0].arg_data[0], 0.1, 1e-9);
  ASSERT_EQ(flat_cleaned.instructions[1].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_NEAR(flat_cleaned.instructions[1].arg_data[0], 0.4, 1e-9);
}

TEST(common, DemFromCountsSimpleTwoErrors) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.25) D0
        error(0.35) D1
        detector(0, 0, 0) D0
        detector(0, 0, 0) D1
      )DEM");

  std::vector<size_t> counts{5, 7};
  size_t num_shots = 20;
  stim::DetectorErrorModel out_dem = common::dem_from_counts(dem, counts, num_shots);

  auto flat = out_dem.flattened();
  ASSERT_EQ(out_dem.count_errors(), 2);

  ASSERT_GE(flat.instructions.size(), 2);
  EXPECT_EQ(flat.instructions[0].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_NEAR(flat.instructions[0].arg_data[0], 0.25, 1e-9);
  EXPECT_EQ(flat.instructions[1].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_NEAR(flat.instructions[1].arg_data[0], 0.35, 1e-9);
}

TEST(common, RemoveZeroProbabilityErrors) {
  stim::DetectorErrorModel dem(R"DEM(
        error(0.1) D0
        error(0) D1
        error(0.2) D2
        detector(0, 0, 0) D0
        detector(0, 0, 0) D1
        detector(0, 0, 0) D2
      )DEM");

  std::vector<size_t> error_index_map;
  stim::DetectorErrorModel cleaned = common::remove_zero_probability_errors(dem, error_index_map);

  EXPECT_EQ(cleaned.count_errors(), 2);
  auto flat = cleaned.flattened();
  ASSERT_EQ(flat.instructions[0].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_NEAR(flat.instructions[0].arg_data[0], 0.1, 1e-9);
  ASSERT_EQ(flat.instructions[1].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_NEAR(flat.instructions[1].arg_data[0], 0.2, 1e-9);
}

// Helper function to compare the two methods.
void assert_merged_probabilities_are_equal(double p1, double p2) {
  // Merge probabilities using the exclusive OR formula.
  double merged_p_direct = p1 + p2 - 2 * p1 * p2;

  // Convert to likelihood costs, merge, and then convert back.
  double cost1 = std::log(p1 / (1 - p1));
  double cost2 = std::log(p2 / (1 - p2));
  double merged_cost = common::merge_weights(cost1, cost2);
  double merged_p_via_costs = 1 / (1 + std::exp(merged_cost));

  // The two methods should produce nearly same results.
  ASSERT_NEAR(merged_p_direct, merged_p_via_costs, 1e-12);
}

TEST(CommonTest, merge_weights_is_equivalent_to_probability_xor) {
  // Test with small probabilities
  assert_merged_probabilities_are_equal(0.001, 0.002);

  // Test with larger probabilities
  assert_merged_probabilities_are_equal(0.1, 0.25);

  // Test with a mix of small and large probabilities
  assert_merged_probabilities_are_equal(0.05, 0.8);

  // Test with a probability close to 0.5, where the formula is sensitive
  assert_merged_probabilities_are_equal(0.49, 0.51);

  // Test with identical probabilities
  assert_merged_probabilities_are_equal(0.01, 0.01);
}

// Helper function to create a simple DEM with two identical errors.
stim::DetectorErrorModel create_dem_with_two_errors(double p1, double p2) {
  stim::DetectorErrorModel dem;
  std::vector<stim::DemTarget> targets = {stim::DemTarget::relative_detector_id(0)};

  dem.append_error_instruction(p1, targets, "");
  dem.append_error_instruction(p2, targets, "");
  return dem;
}

// Function to get the probability from a merged DEM.
double get_merged_probability(const stim::DetectorErrorModel& merged_dem) {
  if (merged_dem.instructions.size() != 1 ||
      merged_dem.instructions[0].type != stim::DemInstructionType::DEM_ERROR) {
    throw std::runtime_error("Expected a single DEM_ERROR instruction in the merged model.");
  }
  return merged_dem.instructions[0].arg_data[0];
}

TEST(CommonTest, merge_indistinguishable_errors_two_errors) {
  // Case 1: Both probabilities are low.
  double p1 = 0.1;
  double p2 = 0.2;
  double expected_merged_p = p1 * (1 - p2) + p2 * (1 - p1);
  auto dem1 = create_dem_with_two_errors(p1, p2);
  std::vector<size_t> error_index_map;
  auto merged_dem1 = common::merge_indistinguishable_errors(dem1, error_index_map);
  ASSERT_NEAR(get_merged_probability(merged_dem1), expected_merged_p, 1e-9);

  // Case 2: One low, one high probability.
  p1 = 0.1;
  p2 = 0.8;
  expected_merged_p = p1 * (1 - p2) + p2 * (1 - p1);
  auto dem2 = create_dem_with_two_errors(p1, p2);
  auto merged_dem2 = common::merge_indistinguishable_errors(dem2, error_index_map);
  ASSERT_NEAR(get_merged_probability(merged_dem2), expected_merged_p, 1e-9);

  // Case 3: One high, one low probability.
  p1 = 0.8;
  p2 = 0.1;
  expected_merged_p = p1 * (1 - p2) + p2 * (1 - p1);
  auto dem3 = create_dem_with_two_errors(p1, p2);
  auto merged_dem3 = common::merge_indistinguishable_errors(dem3, error_index_map);
  ASSERT_NEAR(get_merged_probability(merged_dem3), expected_merged_p, 1e-9);

  // Case 4: Both probabilities are high.
  p1 = 0.8;
  p2 = 0.9;
  expected_merged_p = p1 * (1 - p2) + p2 * (1 - p1);
  auto dem4 = create_dem_with_two_errors(p1, p2);
  auto merged_dem4 = common::merge_indistinguishable_errors(dem4, error_index_map);
  ASSERT_NEAR(get_merged_probability(merged_dem4), expected_merged_p, 1e-9);
}

// Reads the detectors and observables back out of an error instruction, using
// the same parsing the decoders use, so these tests check what the decoder
// would see rather than the instruction's raw target list.
common::Symptom symptom_of(const stim::DemInstruction& instruction) {
  return common::Error(instruction).symptom;
}

TEST(common, DemFromCheckMatricesBuildsOneErrorPerColumn) {
  // H, 3 detectors by 3 errors, columns {0}, {0, 1}, {2}.
  const int64_t h_indptr[] = {0, 1, 3, 4};
  const int64_t h_indices[] = {0, 0, 1, 2};
  // L, 1 observable by 3 errors, columns {}, {0}, {0}.
  const int64_t l_indptr[] = {0, 0, 1, 2};
  const int64_t l_indices[] = {0, 0};
  const double priors[] = {0.1, 0.2, 0.3};

  common::CscView<int64_t> h{h_indices, h_indptr, 3, 3, 4};
  common::CscView<int64_t> l{l_indices, l_indptr, 1, 3, 2};

  stim::DetectorErrorModel dem = common::dem_from_check_matrices(h, l, priors);
  auto flat = dem.flattened();

  ASSERT_EQ(dem.count_errors(), 3);

  std::vector<const stim::DemInstruction*> errors;
  for (const stim::DemInstruction& instruction : flat.instructions) {
    if (instruction.type == stim::DemInstructionType::DEM_ERROR) {
      errors.push_back(&instruction);
    }
  }
  ASSERT_EQ(errors.size(), 3);

  EXPECT_NEAR(errors[0]->arg_data[0], 0.1, 1e-9);
  EXPECT_EQ(symptom_of(*errors[0]).detectors, (std::vector<int>{0}));
  EXPECT_EQ(symptom_of(*errors[0]).observables, (std::vector<int>{}));

  EXPECT_NEAR(errors[1]->arg_data[0], 0.2, 1e-9);
  EXPECT_EQ(symptom_of(*errors[1]).detectors, (std::vector<int>{0, 1}));
  EXPECT_EQ(symptom_of(*errors[1]).observables, (std::vector<int>{0}));

  EXPECT_NEAR(errors[2]->arg_data[0], 0.3, 1e-9);
  EXPECT_EQ(symptom_of(*errors[2]).detectors, (std::vector<int>{2}));
  EXPECT_EQ(symptom_of(*errors[2]).observables, (std::vector<int>{0}));
}

TEST(common, DemFromCheckMatricesSupportsArbitraryColumnWeight) {
  // A single column flipping four detectors. PyMatching rejects this because
  // blossom needs graphlike columns; Tesseract has no such constraint.
  const int64_t h_indptr[] = {0, 4};
  const int64_t h_indices[] = {0, 1, 2, 3};
  const int64_t l_indptr[] = {0, 1};
  const int64_t l_indices[] = {0};
  const double priors[] = {0.25};

  common::CscView<int64_t> h{h_indices, h_indptr, 4, 1, 4};
  common::CscView<int64_t> l{l_indices, l_indptr, 1, 1, 1};

  stim::DetectorErrorModel dem = common::dem_from_check_matrices(h, l, priors);
  auto flat = dem.flattened();

  ASSERT_EQ(dem.count_errors(), 1);
  ASSERT_EQ(flat.instructions[0].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_EQ(symptom_of(flat.instructions[0]).detectors, (std::vector<int>{0, 1, 2, 3}));
}

TEST(common, DemFromCheckMatricesKeepsColumnsWithNoDetectors) {
  // Column 1 flips an observable but no detector, i.e. an undetectable error.
  // Column 2 flips nothing at all. The dem input path keeps both, so this one
  // must too, or the two ways of building a decoder disagree on the same input.
  const int64_t h_indptr[] = {0, 1, 1, 1};
  const int64_t h_indices[] = {0};
  const int64_t l_indptr[] = {0, 0, 1, 1};
  const int64_t l_indices[] = {0};
  const double priors[] = {0.1, 0.2, 0.3};

  common::CscView<int64_t> h{h_indices, h_indptr, 1, 3, 1};
  common::CscView<int64_t> l{l_indices, l_indptr, 1, 3, 1};

  stim::DetectorErrorModel dem = common::dem_from_check_matrices(h, l, priors);

  EXPECT_EQ(dem.count_errors(), 3);

  auto flat = dem.flattened();
  std::vector<const stim::DemInstruction*> errors;
  for (const stim::DemInstruction& instruction : flat.instructions) {
    if (instruction.type == stim::DemInstructionType::DEM_ERROR) {
      errors.push_back(&instruction);
    }
  }
  ASSERT_EQ(errors.size(), 3);
  EXPECT_EQ(symptom_of(*errors[1]).detectors, (std::vector<int>{}));
  EXPECT_EQ(symptom_of(*errors[1]).observables, (std::vector<int>{0}));
  EXPECT_EQ(symptom_of(*errors[2]).detectors, (std::vector<int>{}));
  EXPECT_EQ(symptom_of(*errors[2]).observables, (std::vector<int>{}));
}

TEST(common, DemFromCheckMatricesPinsCountsToMatrixShape) {
  // H has 5 rows but only rows 0 and 1 are ever referenced; L has 3 rows but
  // only row 0 is referenced. Detector and observable counts come from the
  // matrix shape the caller supplied, not from the highest index used.
  const int64_t h_indptr[] = {0, 1, 2};
  const int64_t h_indices[] = {0, 1};
  const int64_t l_indptr[] = {0, 1, 1};
  const int64_t l_indices[] = {0};
  const double priors[] = {0.1, 0.2};

  common::CscView<int64_t> h{h_indices, h_indptr, 5, 2, 2};
  common::CscView<int64_t> l{l_indices, l_indptr, 3, 2, 1};

  stim::DetectorErrorModel dem = common::dem_from_check_matrices(h, l, priors);

  EXPECT_EQ(dem.count_detectors(), 5);
  EXPECT_EQ(dem.count_observables(), 3);
  EXPECT_EQ(dem.count_errors(), 2);
}

TEST(common, DemFromCheckMatricesKeepsZeroProbabilityColumns) {
  // A zero probability column is emitted as error(0), exactly as it would be
  // in a hand written dem, and is then removed by the existing preprocessing
  // pass with its column index mapped to size_t::max().
  const int64_t h_indptr[] = {0, 1, 2, 3};
  const int64_t h_indices[] = {0, 1, 2};
  const int64_t l_indptr[] = {0, 0, 0, 0};
  const int64_t* l_indices = nullptr;
  const double priors[] = {0.1, 0.0, 0.3};

  common::CscView<int64_t> h{h_indices, h_indptr, 3, 3, 3};
  common::CscView<int64_t> l{l_indices, l_indptr, 1, 3, 0};

  stim::DetectorErrorModel dem = common::dem_from_check_matrices(h, l, priors);
  ASSERT_EQ(dem.count_errors(), 3);

  std::vector<size_t> error_index_map;
  stim::DetectorErrorModel cleaned = common::remove_zero_probability_errors(dem, error_index_map);

  EXPECT_EQ(cleaned.count_errors(), 2);
  ASSERT_EQ(error_index_map.size(), 3);
  EXPECT_EQ(error_index_map[0], 0u);
  EXPECT_EQ(error_index_map[1], std::numeric_limits<size_t>::max());
  EXPECT_EQ(error_index_map[2], 1u);
}

TEST(common, DemFromCheckMatricesAcceptsMixedIndexWidths) {
  // scipy hands out int32 indices for small matrices and int64 for large ones,
  // and H and L are independent, so the two widths have to be able to differ
  // without either being converted first.
  const int32_t h_indptr[] = {0, 1, 3};
  const int32_t h_indices[] = {0, 0, 1};
  const int64_t l_indptr[] = {0, 1, 1};
  const int64_t l_indices[] = {0};
  const double priors[] = {0.1, 0.2};

  common::CscView<int32_t> h{h_indices, h_indptr, 2, 2, 3};
  common::CscView<int64_t> l{l_indices, l_indptr, 1, 2, 1};

  stim::DetectorErrorModel dem = common::dem_from_check_matrices(h, l, priors);
  auto flat = dem.flattened();

  ASSERT_EQ(dem.count_errors(), 2);
  ASSERT_EQ(flat.instructions[0].type, stim::DemInstructionType::DEM_ERROR);
  EXPECT_EQ(symptom_of(flat.instructions[0]).detectors, (std::vector<int>{0}));
  EXPECT_EQ(symptom_of(flat.instructions[0]).observables, (std::vector<int>{0}));
  EXPECT_EQ(symptom_of(flat.instructions[1]).detectors, (std::vector<int>{0, 1}));
}

TEST(common, DemFromCheckMatricesRejectsMalformedInput) {
  const int64_t h_indptr[] = {0, 1, 2};
  const int64_t h_indices[] = {0, 1};
  const int64_t l_indptr[] = {0, 1, 1};
  const int64_t l_indices[] = {0};
  const double priors[] = {0.1, 0.2};

  common::CscView<int64_t> h{h_indices, h_indptr, 2, 2, 2};

  // L has fewer columns than H. Its indptr is one shorter to match.
  const int64_t short_l_indptr[] = {0, 1};
  common::CscView<int64_t> short_l{l_indices, short_l_indptr, 1, 1, 1};
  EXPECT_THROW(common::dem_from_check_matrices(h, short_l, priors), std::invalid_argument);

  // indptr runs off the end of indices.
  const int64_t overrun_indptr[] = {0, 1, 9};
  common::CscView<int64_t> overrun_h{h_indices, overrun_indptr, 2, 2, 2};
  common::CscView<int64_t> l{l_indices, l_indptr, 1, 2, 1};
  EXPECT_THROW(common::dem_from_check_matrices(overrun_h, l, priors), std::invalid_argument);

  // A row index outside the declared number of rows.
  const int64_t bad_indices[] = {0, 7};
  common::CscView<int64_t> bad_h{bad_indices, h_indptr, 2, 2, 2};
  EXPECT_THROW(common::dem_from_check_matrices(bad_h, l, priors), std::invalid_argument);

  // A prior outside [0, 1], and a NaN prior.
  const double out_of_range_priors[] = {0.1, 1.5};
  EXPECT_THROW(common::dem_from_check_matrices(h, l, out_of_range_priors), std::invalid_argument);
  const double nan_priors[] = {0.1, std::numeric_limits<double>::quiet_NaN()};
  EXPECT_THROW(common::dem_from_check_matrices(h, l, nan_priors), std::invalid_argument);
}

}  // namespace
}  // namespace tesseract_decoder
