from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING
import numpy as np
import json 
if TYPE_CHECKING:
    from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_final_answer_log_entity import direct_probability_ddm_final_answer_log_entity
    from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_evidence_log_entity import direct_probability_ddm_evidence_log_entity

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

    evidence_map: dict[int, direct_probability_ddm_evidence_log_entity] = field(default_factory=dict)
    final_answer_log_entity: Optional[direct_probability_ddm_final_answer_log_entity] = field(default=None,repr=False)

    def validate(self): 
        if self.ID is None:
            raise Exception('log_detail_ID required')
        
        if self.evidence_log_entity is None:
            raise Exception('evidence_log_entity required')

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
            evidence.validate()


    def create_evidence_map(self, tokenizer, response, prompt:str, prompt_token_ids: list[int], final_answer_instruction: str, number_of_evidence: int) -> None: 
        token_ids = response.token_ids 
        token_count = len(response.logprobs)
        base = token_count // number_of_evidence
        remainder = token_count % number_of_evidence
        
        intruction_tokens = tokenizer.encode(final_answer_instruction, add_special_tokens=False)        
        e_0 = direct_probability_ddm_evidence_log_entity()
        e_0.evidence_number = 0
        e_0.log_detail = self
        e_0.partial_prompt = prompt
        e_0.instruction_tokens = intruction_tokens
        e_0.partial_prompt_tokens = prompt_token_ids
        self.evidence_map[0] = e_0
        
        start = 0
        for i in range(1, number_of_evidence):
            group_size = base + (1 if i < remainder else 0)
            partial_prompt_tokens_list = prompt_token_ids + list(token_ids[:start + group_size])
            partial_prompt = tokenizer.decode(partial_prompt_tokens_list, skip_special_tokens=True)

            e_i = direct_probability_ddm_evidence_log_entity()
            e_i.evidence_number = 0
            e_i.log_detail = self
            e_i.partial_prompt = partial_prompt
            e_i.instruction_tokens = intruction_tokens
            e_i.partial_prompt_tokens = partial_prompt_tokens_list
            self.evidence_map[i] = e_i
            
            start += group_size

    def get_last_layer_representations_numpy(self) -> np.ndarray: 
        return np.array(json.loads(self.last_layer_representations),dtype=np.float64)
