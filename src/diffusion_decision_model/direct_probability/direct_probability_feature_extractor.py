from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_entity import direct_probability_ddm_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_final_answer_log_entity import direct_probability_ddm_final_answer_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_detail_entity import direct_probability_ddm_log_detail_entity
import numpy as np


class direct_probability_feature_extractor:

    EPSILON = 1e-12

    @staticmethod
    def _get_evidence_map(log_detail):
        evidence_list = list(log_detail.evidence_map.values())
        evidence_list.sort(key=lambda evidence: evidence.evidence_number)
        return evidence_list

    @staticmethod
    def _calculate_linear_fit_r2(values: np.ndarray) -> float:
        n = len(values)
        if n < 2:
            return np.nan

        x = np.arange(n, dtype=float)
        slope, intercept = np.polyfit(x, values, deg=1)
        predictions = slope * x + intercept

        ss_res = np.sum((values - predictions) ** 2)
        ss_tot = np.sum((values - np.mean(values)) ** 2)
        if ss_tot < direct_probability_feature_extractor.EPSILON:
            return 1.0 if ss_res < direct_probability_feature_extractor.EPSILON else 0.0

        return float(1.0 - ss_res / ss_tot)

    @staticmethod
    def _calculate_slope(values: np.ndarray) -> float:
        if len(values) < 2:
            return np.nan

        x = np.arange(len(values), dtype=float)
        slope, _ = np.polyfit(x, values, deg=1)
        return float(slope)

    @staticmethod
    def _calculate_ig_entropy(probabilities: np.ndarray) -> float:
        probabilities = probabilities[probabilities > direct_probability_feature_extractor.EPSILON]

        if len(probabilities) == 0:
            return 0.0

        return float(-np.sum(probabilities * np.log(probabilities)))

    @staticmethod
    def _calculate_effective_number(probabilities: np.ndarray) -> float:
        entropy = direct_probability_feature_extractor._calculate_ig_entropy(probabilities)
        return float(np.exp(entropy))

    @staticmethod
    def _calculate_top_k_ratio(probabilities: np.ndarray, k: int = 3) -> float:
        top_k = np.sort(probabilities)[-k:]
        return float(np.sum(top_k))

    @staticmethod
    def _calculate_sign_changes(values: np.ndarray) -> int:
        nonzero_values = values[values != 0]
        if len(nonzero_values) < 2:
            return 0

        signs = np.sign(nonzero_values)
        return int(np.sum(signs[1:] != signs[:-1]))

    @staticmethod
    def _calculate_autocorrelation(values: np.ndarray, k: int = 1) -> float:
        n = len(values)
        if n <= k:
            return np.nan

        centered = values - np.mean(values)
        denominator = np.sum(centered ** 2)
        if denominator < direct_probability_feature_extractor.EPSILON:
            return np.nan

        numerator = np.sum(centered[k:] * centered[:-k])
        return float(numerator / denominator)

    @staticmethod
    def _calculate_mean_segments(values: np.ndarray) -> tuple[float, float, float]:
        n = len(values)
        early_end = max(1, int(np.floor(n * 0.25)))
        late_start = min(n - 1, int(np.floor(n * 0.75)))

        early = values[:early_end]
        middle = values[early_end:late_start]
        late = values[late_start:]

        if len(middle) == 0:
            raise ValueError("Not enough evidence items to calculate Early, Middle and Late features.")

        return (
            float(np.mean(early)),
            float(np.mean(middle)),
            float(np.mean(late))
        )

    # ==================================================
    # Validate and extract evidence values
    # ==================================================

    @classmethod
    def _extract_evidence_values(cls, log_detail):
        evidence_list = list(log_detail.evidence_map.values())

        if not evidence_list:
            raise ValueError("Rollout has no evidence.")

        if any(evidence.evidence_number is None for evidence in evidence_list):
            raise ValueError("Missing evidence_number.")

        evidence_list = cls._get_evidence_map(log_detail)
        evidence_numbers = [evidence.evidence_number for evidence in evidence_list]
        if len(set(evidence_numbers)) != len(evidence_numbers):
            raise ValueError("Duplicate evidence_number.")

        if len(evidence_list) < 4:
            raise ValueError("At least 4 evidence items are required.")

        raw_ig = np.asarray([float(evidence.evidence_gain_loss) for evidence in evidence_list], dtype=float)
        normalized_probabilities = np.asarray([float(evidence.evidence_gain_loss_temperature_normalized) for evidence in evidence_list], dtype=float)

        if not np.all(np.isfinite(raw_ig)):
            raise ValueError("Raw IG contains NaN or infinite values.")

        if not np.all(np.isfinite(normalized_probabilities)):
            raise ValueError("Normalized probabilities contain NaN or infinite values.")

        if np.any(normalized_probabilities < 0):
            raise ValueError("Normalized probabilities cannot be negative.")

        return (evidence_numbers, raw_ig, normalized_probabilities)

    # ==================================================
    # Shared feature calculation and storage
    # ==================================================

    @classmethod
    def _calculate_and_store_features(
        cls,
        entity: (direct_probability_ddm_final_answer_log_entity | direct_probability_ddm_log_detail_entity),
        ig_values: np.ndarray,
        probabilities: np.ndarray,
        n_rollouts: int,
        n_evidence: int
    ):

        ig_values = np.asarray(ig_values, dtype=float)
        probabilities = np.asarray(probabilities, dtype=float)

        # --------------------------------------------------
        # Normalize probability distribution
        # --------------------------------------------------

        probability_sum = np.sum(probabilities)
        if probability_sum <= cls.EPSILON:
            raise ValueError("The normalized IG probability distribution has zero total probability.")
        probabilities = probabilities / probability_sum

        # --------------------------------------------------
        # 1. Global Features (5)
        # --------------------------------------------------

        entity.total_ig = float(np.sum(ig_values))
        entity.mean_ig = float(np.mean(ig_values))
        entity.std_ig = float(np.std(ig_values))
        entity.max_ig = float(np.max(ig_values))
        entity.min_ig = float(np.min(ig_values))

        # --------------------------------------------------
        # 2. Distributional Features (3)
        # --------------------------------------------------

        entity.ig_entropy = cls._calculate_ig_entropy(probabilities)
        entity.effective_number = cls._calculate_effective_number(probabilities)
        entity.top_3_ig_ratio = cls._calculate_top_k_ratio(probabilities, k=3)

        # --------------------------------------------------
        # 3. Temporal Features (4)
        # --------------------------------------------------

        entity.early_ig, entity.middle_ig, entity.late_ig = cls._calculate_mean_segments(ig_values)
        entity.ig_slope = cls._calculate_slope(ig_values)

        # --------------------------------------------------
        # 4. Stability Features (3)
        # --------------------------------------------------

        entity.ig_variance = float(np.var(ig_values))
        entity.negative_ig_ratio = float(np.mean(ig_values < 0))
        entity.ig_sign_changes = cls._calculate_sign_changes(ig_values)

        # --------------------------------------------------
        # 5. Dynamic Feature (1)
        # --------------------------------------------------

        entity.linear_fit_r2 = cls._calculate_linear_fit_r2(ig_values)

        # --------------------------------------------------
        # 6. Autocorrelation Feature (1)
        # --------------------------------------------------

        entity.ig_autocorrelation_lag_1 = cls._calculate_autocorrelation(ig_values, k=1)

        # --------------------------------------------------
        # 7. Metadata
        # --------------------------------------------------

        entity.num_rollouts = n_rollouts
        entity.num_evidence = n_evidence

        return entity

    # ==================================================
    # Extract features for a single rollout
    # ==================================================

    @classmethod
    def extract_log_detail(cls, log_detail: direct_probability_ddm_log_detail_entity) -> direct_probability_ddm_log_detail_entity:
        evidence_numbers, raw_ig, normalized_probabilities = cls._extract_evidence_values(log_detail)

        # Step 0 is the initial loss, not information gain.
        detail_ig = raw_ig[1:]
        cls._calculate_and_store_features(
            entity = log_detail,
            ig_values=detail_ig,
            probabilities=normalized_probabilities,
            n_rollouts=1,
            n_evidence=len(evidence_numbers)
        )

        return log_detail

    # ==================================================
    # Extract features for final answer and all rollouts
    # ==================================================

    @classmethod
    def extract_final_answer(cls, final_answer_log_entity: direct_probability_ddm_final_answer_log_entity) -> direct_probability_ddm_final_answer_log_entity:
        rollout_list = final_answer_log_entity.self_consistency_list

        if not rollout_list:
            return final_answer_log_entity

        raw_ig_matrix = []
        normalized_probability_matrix = []
        reference_evidence_numbers = None
        rollout_errors = []

        # --------------------------------------------------
        # 1. Calculate individual rollout features
        # --------------------------------------------------

        for rollout_index, log_detail in enumerate(rollout_list):
            try:
                evidence_numbers, raw_ig, normalized_probabilities = cls._extract_evidence_values(log_detail)

                # Calculate features using only the
                # evidence of the current rollout.

                cls._calculate_and_store_features(
                    entity=log_detail,
                    ig_values=raw_ig[1:],
                    probabilities=normalized_probabilities,
                    n_rollouts=1,
                    n_evidence=len(evidence_numbers)
                )

                # Collect values for final answer features.
                if reference_evidence_numbers is None:
                    reference_evidence_numbers = evidence_numbers
                elif evidence_numbers != reference_evidence_numbers:
                    raise ValueError("All rollouts must contain the same evidence numbers in the same order.")

                raw_ig_matrix.append(raw_ig)
                normalized_probability_matrix.append(normalized_probabilities)
            except Exception as e:
                rollout_errors.append(rollout_index)
                print(f"[WARN]: feature extractor rollout {rollout_index}: {e}")

        # Do not calculate final answer features from
        # an incomplete set of rollouts.
        if rollout_errors:
            print(f"[WARN]: final answer feature extraction skipped. Invalid rollouts: {rollout_errors}")
            return final_answer_log_entity

        # --------------------------------------------------
        # 2. Convert rollout values into matrices
        # --------------------------------------------------

        raw_ig_matrix = np.asarray(raw_ig_matrix, dtype=float)
        normalized_probability_matrix = np.asarray(normalized_probability_matrix, dtype=float)

        n_rollouts = raw_ig_matrix.shape[0]
        n_evidence = raw_ig_matrix.shape[1]

        # --------------------------------------------------
        # 3. Average IG across rollouts
        # --------------------------------------------------

        detail_ig_matrix = raw_ig_matrix[:, 1:]
        mean_ig = np.mean(detail_ig_matrix, axis=0)
        mean_probabilities = np.mean(normalized_probability_matrix, axis=0)

        # --------------------------------------------------
        # 4. Calculate final answer features
        # --------------------------------------------------

        cls._calculate_and_store_features(
            entity=final_answer_log_entity,
            ig_values=mean_ig,
            probabilities=mean_probabilities,
            n_rollouts=n_rollouts,
            n_evidence=n_evidence
        )

        return final_answer_log_entity

    # ==================================================
    # Extract features for all final answers
    # ==================================================

    @classmethod
    def extract(cls, log: direct_probability_ddm_log_entity) -> direct_probability_ddm_log_entity:
        for final_answer_log in log.final_answer_list:
            try:
                cls.extract_final_answer(final_answer_log)
            except Exception as e:
                print(f"[WARN]: feature extractor {e}")

        return log