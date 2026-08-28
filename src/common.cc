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

#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string vector_to_string(const std::vector<int>& vec) {
  std::stringstream ss;
  ss << "[";
  for (size_t i = 0; i < vec.size(); ++i) {
    ss << vec[i];
    if (i < vec.size() - 1) {
      ss << " ";
    }
  }

  ss << "]";
  return ss.str();
}

}  // namespace

namespace tesseract_decoder {

std::string common::Symptom::str() const {
  std::string s = "Symptom{detectors=";
  s += vector_to_string(detectors);
  s += ", observables=";
  s += vector_to_string(observables);
  s += "}";
  return s;
}

common::Error::Error(const stim::DemInstruction& error) {
  if (error.type != stim::DemInstructionType::DEM_ERROR) {
    throw std::invalid_argument(
        "Error must be loaded from an error dem instruction, but received: " + error.str());
  }
  double probability = error.arg_data[0];
  if (probability < 0 || probability > 1) {
    throw std::invalid_argument("Probability must be between 0 and 1, but received: " +
                                std::to_string(probability));
  }

  std::set<int> detectors_set;
  std::set<int> observables_set;

  for (const stim::DemTarget& target : error.target_data) {
    if (target.is_observable_id()) {
      if (observables_set.find(target.val()) != observables_set.end()) {
        observables_set.erase(target.val());
      } else {
        observables_set.insert(target.val());
      }
    } else if (target.is_relative_detector_id()) {
      if (detectors_set.find(target.val()) != detectors_set.end()) {
        detectors_set.erase(target.val());
      } else {
        detectors_set.insert(target.val());
      }
    }
  }
  // Detectors in the set are already sorted order, which we need so that there
  // is a unique canonical representative for each set of detectors.
  std::vector<int> detectors(detectors_set.begin(), detectors_set.end());
  std::vector<int> observables(observables_set.begin(), observables_set.end());
  likelihood_cost = -1 * std::log(probability / (1 - probability));
  symptom.detectors = detectors;
  symptom.observables = observables;
}

std::string common::Error::str() const {
  std::stringstream ss;
  ss << std::fixed << std::setprecision(6) << likelihood_cost;
  return "Error{cost=" + ss.str() + ", symptom=" + symptom.str() + "}";
}

double common::Error::get_probability() const {
  return 1.0 / (1.0 + std::exp(likelihood_cost));
}

void common::Error::set_with_probability(double p) {
  if (p <= 0 || p >= 1) {
    throw std::invalid_argument("Probability must be between 0 and 1.");
  }
  likelihood_cost = -std::log(p / (1.0 - p));
}

std::vector<stim::DemTarget> common::Symptom::as_dem_instruction_targets() const {
  std::vector<stim::DemTarget> targets;
  for (int d : detectors) {
    targets.push_back(stim::DemTarget::relative_detector_id(d));
  }
  for (int o : observables) {
    targets.push_back(stim::DemTarget::observable_id(o));
  }
  return targets;
}

double common::merge_weights(double a, double b) {
  auto sgn = std::copysign(1, a) * std::copysign(1, b);
  auto signed_min = sgn * std::min(std::abs(a), std::abs(b));
  return signed_min + std::log(1 + std::exp(-std::abs(a + b))) -
         std::log(1 + std::exp(-std::abs(a - b)));
}

bool common::is_flat(const stim::DetectorErrorModel& dem) {
  for (const stim::DemInstruction& instruction : dem.instructions) {
    if (instruction.type == stim::DemInstructionType::DEM_REPEAT_BLOCK ||
        instruction.type == stim::DemInstructionType::DEM_SHIFT_DETECTORS) {
      return false;
    }
  }
  return true;
}

stim::DetectorErrorModel common::flatten(const stim::DetectorErrorModel& dem) {
  return is_flat(dem) ? dem : dem.flattened();
}

namespace common {

namespace {

// Checks that a csc view is well formed before any of it is read. `name` is
// used in the messages so the caller can tell which of the two matrices is at
// fault.
template <typename IndexT>
void validate_csc_view(const CscView<IndexT>& matrix, const std::string& name) {
  if (matrix.indptr == nullptr) {
    throw std::invalid_argument(name + ".indptr must not be null.");
  }
  if (matrix.indices == nullptr && matrix.num_indices > 0) {
    throw std::invalid_argument(name + ".indices must not be null when it has " +
                                std::to_string(matrix.num_indices) + " entries.");
  }
  if (matrix.indptr[0] != 0) {
    throw std::invalid_argument(name + ".indptr must begin at 0, but begins at " +
                                std::to_string(matrix.indptr[0]) + ".");
  }
  for (size_t column = 0; column < matrix.num_cols; ++column) {
    IndexT begin = matrix.indptr[column];
    IndexT end = matrix.indptr[column + 1];
    if (end < begin) {
      throw std::invalid_argument(name + ".indptr must be non-decreasing, but entry " +
                                  std::to_string(column + 1) + " is " + std::to_string(end) +
                                  " and entry " + std::to_string(column) + " is " +
                                  std::to_string(begin) + ".");
    }
    if (static_cast<size_t>(end) > matrix.num_indices) {
      throw std::invalid_argument(name + ".indptr entry " + std::to_string(column + 1) + " is " +
                                  std::to_string(end) + ", which exceeds the " +
                                  std::to_string(matrix.num_indices) + " entries in " + name +
                                  ".indices.");
    }
  }
  for (size_t i = 0; i < matrix.num_indices; ++i) {
    IndexT row = matrix.indices[i];
    if (row < 0 || static_cast<size_t>(row) >= matrix.num_rows) {
      throw std::invalid_argument(name + ".indices contains row index " + std::to_string(row) +
                                  ", which is outside the " + std::to_string(matrix.num_rows) +
                                  " rows of " + name + ".");
    }
  }
}

}  // namespace

template <typename HIndexT, typename LIndexT>
stim::DetectorErrorModel dem_from_check_matrices(const CscView<HIndexT>& h,
                                                 const CscView<LIndexT>& l, const double* priors) {
  if (h.num_cols != l.num_cols) {
    throw std::invalid_argument("The check matrix has " + std::to_string(h.num_cols) +
                                " columns but the observables matrix has " +
                                std::to_string(l.num_cols) +
                                ". Both must have one column per error.");
  }
  if (priors == nullptr && h.num_cols > 0) {
    throw std::invalid_argument("priors must not be null when there is at least one error.");
  }
  validate_csc_view(h, "check_matrix");
  validate_csc_view(l, "observables_matrix");

  stim::DetectorErrorModel dem;
  std::vector<stim::DemTarget> targets;
  for (size_t column = 0; column < h.num_cols; ++column) {
    double probability = priors[column];
    // Written as a negated range test so that a NaN prior is rejected too.
    if (!(probability >= 0 && probability <= 1)) {
      throw std::invalid_argument("priors[" + std::to_string(column) + "] is " +
                                  std::to_string(probability) +
                                  ", but every prior must be between 0 and 1.");
    }

    targets.clear();
    for (HIndexT i = h.indptr[column]; i < h.indptr[column + 1]; ++i) {
      targets.push_back(stim::DemTarget::relative_detector_id(h.indices[i]));
    }
    for (LIndexT i = l.indptr[column]; i < l.indptr[column + 1]; ++i) {
      targets.push_back(stim::DemTarget::observable_id(l.indices[i]));
    }
    dem.append_error_instruction(probability, targets, /*tag=*/"");
  }

  // A dem takes its detector and observable counts from the largest index any
  // instruction mentions, so a matrix whose trailing rows are all zero would
  // otherwise produce a model claiming fewer detectors than the caller has.
  // These two declarations pin the counts to the shapes that were passed in.
  // Neither is an error instruction, so neither disturbs the column indexing.
  if (h.num_rows > 0) {
    dem.append_detector_instruction({}, stim::DemTarget::relative_detector_id(h.num_rows - 1),
                                    /*tag=*/"");
  }
  if (l.num_rows > 0) {
    dem.append_logical_observable_instruction(stim::DemTarget::observable_id(l.num_rows - 1),
                                              /*tag=*/"");
  }
  return dem;
}

template stim::DetectorErrorModel dem_from_check_matrices<int32_t, int32_t>(const CscView<int32_t>&,
                                                                            const CscView<int32_t>&,
                                                                            const double*);
template stim::DetectorErrorModel dem_from_check_matrices<int32_t, int64_t>(const CscView<int32_t>&,
                                                                            const CscView<int64_t>&,
                                                                            const double*);
template stim::DetectorErrorModel dem_from_check_matrices<int64_t, int32_t>(const CscView<int64_t>&,
                                                                            const CscView<int32_t>&,
                                                                            const double*);
template stim::DetectorErrorModel dem_from_check_matrices<int64_t, int64_t>(const CscView<int64_t>&,
                                                                            const CscView<int64_t>&,
                                                                            const double*);

}  // namespace common

stim::DetectorErrorModel common::merge_indistinguishable_errors(
    const stim::DetectorErrorModel& dem, std::vector<size_t>& error_index_map) {
  stim::DetectorErrorModel out_dem;

  error_index_map.clear();

  // Map to track first-seen distinct symptoms.
  std::unordered_map<Symptom, size_t, Symptom::hash> merged_index_by_symptom;
  std::vector<Error> merged_errors;

  for (const stim::DemInstruction& instruction : flatten(dem).instructions) {
    switch (instruction.type) {
      case stim::DemInstructionType::DEM_ERROR: {
        Error error(instruction);
        if (error.symptom.detectors.size() == 0) {
          // TODO: For errors without detectors, the observables should be included if p>0.5
          std::cout << "Warning: the circuit has errors that do not flip any detectors \n";
        }

        auto it = merged_index_by_symptom.find(error.symptom);
        if (it != merged_index_by_symptom.end()) {
          size_t merged_error_index = it->second;
          merged_errors[merged_error_index].likelihood_cost = merge_weights(
              error.likelihood_cost, merged_errors[merged_error_index].likelihood_cost);
          error_index_map.push_back(merged_error_index);
        } else {
          size_t merged_error_index = merged_errors.size();
          merged_index_by_symptom[error.symptom] = merged_error_index;
          merged_errors.push_back(error);
          error_index_map.push_back(merged_error_index);
        }
        break;
      }
      case stim::DemInstructionType::DEM_DETECTOR: {
        out_dem.append_dem_instruction(instruction);
        break;
      }
      case stim::DemInstructionType::DEM_LOGICAL_OBSERVABLE: {
        out_dem.append_dem_instruction(instruction);
        break;
      }
      default:
        throw std::invalid_argument("Unrecognized instruction type: " + instruction.str());
    }
  }
  for (const auto& error : merged_errors) {
    out_dem.append_error_instruction(error.get_probability(),
                                     error.symptom.as_dem_instruction_targets(),
                                     /*tag=*/"");
  }
  return out_dem;
}

stim::DetectorErrorModel common::remove_zero_probability_errors(
    const stim::DetectorErrorModel& dem, std::vector<size_t>& error_index_map) {
  stim::DetectorErrorModel out_dem;
  error_index_map.clear();
  size_t output_error_index = 0;
  for (const stim::DemInstruction& instruction : flatten(dem).instructions) {
    switch (instruction.type) {
      case stim::DemInstructionType::DEM_ERROR:
        if (instruction.arg_data[0] > 0) {
          out_dem.append_dem_instruction(instruction);
          error_index_map.push_back(output_error_index++);
        } else {
          error_index_map.push_back(std::numeric_limits<size_t>::max());
        }
        break;
      case stim::DemInstructionType::DEM_DETECTOR:
        out_dem.append_dem_instruction(instruction);
        break;
      case stim::DemInstructionType::DEM_LOGICAL_OBSERVABLE:
        out_dem.append_dem_instruction(instruction);
        break;
      default:
        throw std::invalid_argument("Unrecognized instruction type: " + instruction.str());
    }
  }
  return out_dem;
}

void common::chain_error_maps(std::vector<size_t>& base_map, const std::vector<size_t>& next_map) {
  for (size_t& ei : base_map) {
    if (ei != std::numeric_limits<size_t>::max()) {
      ei = next_map[ei];
    }
  }
}

std::vector<size_t> common::invert_error_map(const std::vector<size_t>& error_map,
                                             size_t num_output_errors) {
  std::vector<size_t> inverted_map(num_output_errors, std::numeric_limits<size_t>::max());
  for (size_t i = 0; i < error_map.size(); ++i) {
    size_t mapped_index = error_map[i];
    if (mapped_index != std::numeric_limits<size_t>::max() &&
        inverted_map[mapped_index] == std::numeric_limits<size_t>::max()) {
      inverted_map[mapped_index] = i;
    }
  }
  return inverted_map;
}

stim::DetectorErrorModel common::dem_from_counts(const stim::DetectorErrorModel& orig_dem,
                                                 const std::vector<size_t>& error_counts,
                                                 size_t num_shots) {
  stim::DetectorErrorModel flat_dem = flatten(orig_dem);
  if (flat_dem.count_errors() != error_counts.size()) {
    throw std::invalid_argument(
        "Error hits array must be the same size as the number of errors in the "
        "original DEM.");
  }

  stim::DetectorErrorModel out_dem;
  size_t error_index = 0;
  for (const stim::DemInstruction& instruction : flat_dem.instructions) {
    if (instruction.type == stim::DemInstructionType::DEM_ERROR) {
      double est_probability = double(error_counts.at(error_index)) / double(num_shots);
      out_dem.append_error_instruction(est_probability, instruction.target_data, instruction.tag);
      ++error_index;
    } else {
      out_dem.append_dem_instruction(instruction);
    }
  }
  return out_dem;
}

}  // namespace tesseract_decoder
