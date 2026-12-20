from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_entity import direct_probability_ddm_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_final_answer_log_entity import direct_probability_ddm_final_answer_log_entity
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

    @classmethod
    def extract_final_answer(cls, final_answer_log_entity: direct_probability_ddm_final_answer_log_entity) -> direct_probability_ddm_final_answer_log_entity:
        rollout_list = final_answer_log_entity.self_consistency_list

        if not rollout_list:
            return final_answer_log_entity

        # --------------------------------------------------
        # 1. Collect and validate evidence from all rollouts
        # --------------------------------------------------

        rollout_evidence_list = []
        reference_evidence_numbers = None
        for rollout_index, log_detail in enumerate(rollout_list):
            evidence_list = cls._get_evidence_map(log_detail)

            if not evidence_list:
                raise ValueError(f"Rollout {rollout_index} has no evidence.")

            evidence_numbers = [evidence.evidence_number for evidence in evidence_list]
            if any(number is None for number in evidence_numbers):
                raise ValueError(f"Missing evidence_number in rollout {rollout_index}.")

            if len(set(evidence_numbers)) != len(evidence_numbers):
                raise ValueError(f"Duplicate evidence_number in rollout {rollout_index}.")

            if reference_evidence_numbers is None:
                reference_evidence_numbers = evidence_numbers

            elif evidence_numbers != reference_evidence_numbers:
                raise ValueError("All rollouts must contain the same evidence numbers in the same order.")

            rollout_evidence_list.append(evidence_list)

        n_rollouts = len(rollout_evidence_list)
        n_evidence = len(reference_evidence_numbers)

        if n_evidence < 4:
            raise ValueError("At least 4 evidence items are required.")

        # --------------------------------------------------
        # 2. Extract raw IG and normalized probabilities
        # --------------------------------------------------

        raw_ig_matrix = []
        normalized_probability_matrix = []

        for evidence_list in rollout_evidence_list:
            raw_ig_row = []
            normalized_probability_row = []

            for evidence in evidence_list:
                raw_ig = evidence.evidence_gain_loss
                normalized_probability = evidence.evidence_gain_loss_temperature_normalized

                raw_ig_row.append(float(raw_ig))
                normalized_probability_row.append(float(normalized_probability))

            raw_ig_matrix.append(raw_ig_row)
            normalized_probability_matrix.append(normalized_probability_row)

        raw_ig_matrix = np.asarray(raw_ig_matrix, dtype=float)
        normalized_probability_matrix = np.asarray(normalized_probability_matrix, dtype=float)

        if not np.all(np.isfinite(raw_ig_matrix)):
            raise ValueError("Raw IG contains NaN or infinite values.")

        if not np.all(np.isfinite(normalized_probability_matrix)):
            raise ValueError("Normalized probabilities contain NaN or infinite values.")

        if np.any(normalized_probability_matrix < 0):
            raise ValueError("Normalized probabilities cannot be negative.")

        # --------------------------------------------------
        # 3. Average IG across rollouts for each evidence
        # --------------------------------------------------

        # Fix: step 0 has no step before it, so its value is the loss itself, not a drop (e.g. 6.0 next to drops like 0.5); only steps 1 onward are used.
        mean_ig = np.mean(raw_ig_matrix[:, 1:], axis=0)
        mean_probabilities = np.mean(normalized_probability_matrix, axis=0)

        # Ensure probability vector sums to one.
        probability_sum = np.sum(mean_probabilities)
        if probability_sum <= cls.EPSILON:
            raise ValueError("The normalized IG probability distribution has zero total probability.")

        mean_probabilities = mean_probabilities / probability_sum

        # --------------------------------------------------
        # 4. Global Features (5)
        # --------------------------------------------------

        final_answer_log_entity.total_ig = float(np.sum(mean_ig))
        final_answer_log_entity.mean_ig = float(np.mean(mean_ig))
        final_answer_log_entity.std_ig = float(np.std(mean_ig))
        final_answer_log_entity.max_ig = float(np.max(mean_ig))
        final_answer_log_entity.min_ig = float(np.min(mean_ig))

        # --------------------------------------------------
        # 6. Distributional Features (3)
        # --------------------------------------------------

        final_answer_log_entity.ig_entropy = cls._calculate_ig_entropy(mean_probabilities)
        final_answer_log_entity.effective_number = cls._calculate_effective_number(mean_probabilities)
        final_answer_log_entity.top_3_ig_ratio = cls._calculate_top_k_ratio(mean_probabilities, k=3)

        # --------------------------------------------------
        # 7. Temporal Features (4)
        # --------------------------------------------------

        final_answer_log_entity.early_ig, final_answer_log_entity.middle_ig, final_answer_log_entity.late_ig = cls._calculate_mean_segments(mean_ig)
        final_answer_log_entity.ig_slope = cls._calculate_slope(mean_ig)

        # --------------------------------------------------
        # 8. Stability Features (3)
        # --------------------------------------------------

        final_answer_log_entity.ig_variance = float(np.var(mean_ig))
        final_answer_log_entity.negative_ig_ratio = float(np.mean(mean_ig < 0))
        final_answer_log_entity.ig_sign_changes = cls._calculate_sign_changes(mean_ig)

        # --------------------------------------------------
        # 9. Dynamic Feature (1)
        # --------------------------------------------------

        final_answer_log_entity.linear_fit_r2 = cls._calculate_linear_fit_r2(mean_ig)

        # --------------------------------------------------
        # 10. Autocorrelation Feature (1)
        # --------------------------------------------------

        final_answer_log_entity.ig_autocorrelation_lag_1 = cls._calculate_autocorrelation(mean_ig, k=1)

        # --------------------------------------------------
        # 11. Metadata
        # --------------------------------------------------

        final_answer_log_entity.num_rollouts = n_rollouts
        final_answer_log_entity.num_evidence = n_evidence
        return final_answer_log_entity

    @classmethod
    def extract(cls, log: direct_probability_ddm_log_entity) -> direct_probability_ddm_log_entity:
        for final_answer_log in log.final_answer_list:
            # Fix: an error here stopped the whole run before it was saved (a batch out of memory leaves a gain empty).
            # The answer is kept with blank features.
            try:
                cls.extract_final_answer(final_answer_log)
            except Exception as e:
                print(f"[WARN]: feature extractor {e}")

        return log
