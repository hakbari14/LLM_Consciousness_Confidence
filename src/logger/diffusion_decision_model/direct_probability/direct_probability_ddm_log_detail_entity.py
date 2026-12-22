from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING
import numpy as np
import json 
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_evidence_log_entity import direct_probability_ddm_evidence_log_entity

if TYPE_CHECKING:
    from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_final_answer_log_entity import direct_probability_ddm_final_answer_log_entity

@dataclass
class direct_probability_ddm_log_detail_entity:

    ID : Optional[int] = None

    prompt : Optional[str] = None
    completion : Optional[str] = None
    token_count : Optional[int] = None
    final_answer : Optional[str] = None
    compared_final_answer : Optional[str] = None
    accuracy : Optional[bool] = None

    completion_loss : Optional[float] = 0.0
    sequence_probability : Optional[float] = 0.0
    length_normalized_sequence_probability : Optional[float] = 0.0
    mean_entropy : Optional[float] = 0.0
    entropy : Optional[float] = 0.0
    last_layer_representations : Optional[str] = None

    # Global Features (5)
    total_ig: Optional[float] = None
    mean_ig: Optional[float] = None
    std_ig: Optional[float] = None
    max_ig: Optional[float] = None
    min_ig: Optional[float] = None

    # Distributional Features (3)
    ig_entropy: Optional[float] = None
    effective_number: Optional[float] = None
    top_3_ig_ratio: Optional[float] = None

    # Temporal Features (4)
    early_ig: Optional[float] = None
    middle_ig: Optional[float] = None
    late_ig: Optional[float] = None
    ig_slope: Optional[float] = None

    # Stability Features (3)
    ig_variance: Optional[float] = None
    negative_ig_ratio: Optional[float] = None
    ig_sign_changes: Optional[int] = None

    # Dynamic Feature (1)
    linear_fit_r2: Optional[float] = None

    # Autocorrelation Feature (1)
    ig_autocorrelation_lag_1: Optional[float] = None

    num_rollouts: Optional[int] = None
    num_evidence: Optional[int] = None

    evidence_map: dict[int, direct_probability_ddm_evidence_log_entity] = field(default_factory=dict)
    final_answer_log_entity: Optional[direct_probability_ddm_final_answer_log_entity] = field(default=None,repr=False)

    def validate(self): 
        if self.ID is None:
            raise Exception('log_detail_ID required')
        
        if self.final_answer_log_entity is None:
            raise Exception('final_answer_log_entity required')

        if self.token_count is None:
            raise Exception('token count required')

        if self.accuracy is None:
            raise Exception('accuracy required')

        if self.compared_final_answer != self.final_answer_log_entity.compared_final_answer:
                raise Exception('final answer is not equal')
        
        for _, evidence in self.evidence_map.items():
            evidence: direct_probability_ddm_evidence_log_entity
            evidence.validate_partial()


    def create_evidence_map(self, tokenizer, response, prompt_token_ids: list[int], final_answer_instruction: str, final_answer: str, number_of_evidence: int) -> None: 
        token_ids = response.token_ids 
        token_count = len(response.logprobs)
        base = token_count // number_of_evidence
        remainder = token_count % number_of_evidence
        
        # Fix: the model writes a brace and its neighbour as one token: "{\", "{(", "}.".  A brace on its own looked
        # unlikely and raised the loss, so both braces and the full stop are scored together with the answer.
        intruction_tokens = tokenizer.encode(final_answer_instruction.removesuffix('{'), add_special_tokens=False)
        final_answer_tokens = tokenizer.encode('{' + final_answer + '}.', add_special_tokens=False)
        e_0 = direct_probability_ddm_evidence_log_entity()
        e_0.evidence_number = 0
        e_0.log_detail = self
        e_0.instruction_tokens = intruction_tokens
        e_0.partial_prompt_tokens = prompt_token_ids
        e_0.final_answer_tokens = final_answer_tokens
        e_0.text = tokenizer.decode(e_0.to_text_token_list(), skip_special_tokens=True)
        self.evidence_map[0] = e_0
        
        start = 0
        for i in range(1, number_of_evidence):
            group_size = base + (1 if i < remainder else 0)
            partial_prompt_tokens_list = prompt_token_ids + list(token_ids[:start + group_size])

            e_i = direct_probability_ddm_evidence_log_entity()
            e_i.evidence_number = i
            e_i.log_detail = self
            e_i.partial_prompt_tokens = partial_prompt_tokens_list
            e_i.instruction_tokens = intruction_tokens
            e_i.final_answer_tokens = final_answer_tokens
            e_i.text = tokenizer.decode(e_i.to_text_token_list(), skip_special_tokens=True)
            self.evidence_map[i] = e_i
            
            start += group_size

    def temperature_normalize_final_answer_loss(self, temperature: float = 1.0) -> None:
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        evidence_list = sorted(self.evidence_map.values(), key=lambda x: x.evidence_number)
        values_loss = np.asarray(
            [evidence.final_answer_loss for evidence in evidence_list],
            dtype=np.float64
        )
        logits = -values_loss / temperature

        # Numerical stability
        logits -= logits.max()
        exp_values = np.exp(logits)
        normalized_values = exp_values / exp_values.sum()
        for evidence, value in zip(evidence_list, normalized_values):
            evidence.final_answer_loss_temperature_normalized = float(value)
        
    def temperature_normalize_evidence_gain_loss(self, temperature: float = 1.0) -> None:
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        # Fix: step 0 has no step before it, so it has no gain and takes no share.
        e_0, *evidence_list = sorted(self.evidence_map.values(), key=lambda x: x.evidence_number)
        e_0.evidence_gain_loss_temperature_normalized = 0.0
        values_loss = np.asarray(
            [evidence.evidence_gain_loss for evidence in evidence_list],
            dtype=np.float64
        )
        # Fix: the sign was minus, so the step with the most information got the smallest share.
        logits = values_loss / temperature

        # Numerical stability
        logits -= logits.max()
        exp_values = np.exp(logits)
        normalized_values = exp_values / exp_values.sum()
        for evidence, value in zip(evidence_list, normalized_values):
            evidence.evidence_gain_loss_temperature_normalized = float(value)
       
                
    def get_last_layer_representations_numpy(self) -> np.ndarray: 
        return np.array(json.loads(self.last_layer_representations),dtype=np.float64)
