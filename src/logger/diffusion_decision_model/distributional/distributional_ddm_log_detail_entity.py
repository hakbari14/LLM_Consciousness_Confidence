from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING
import numpy as np
import json 
if TYPE_CHECKING:
    from src.logger.diffusion_decision_model.distributional.distributional_ddm_final_answer_log_entity import distributional_ddm_final_answer_log_entity
    from src.logger.diffusion_decision_model.distributional.distributional_ddm_evidence_log_entity import distributional_ddm_evidence_log_entity

@dataclass
class distributional_ddm_log_detail_entity:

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

    partial_prompt_map: dict[int, str] = field(default_factory=dict)
    partial_prompt_tokens_map: dict[int, list[int]] = field(default_factory=dict)

    final_answer_log_entity: Optional[distributional_ddm_final_answer_log_entity] = field(default=None,repr=False)
    final_answer_log_on_create: Optional[distributional_ddm_final_answer_log_entity] = field(default=None,repr=False)
    evidence_log_entity: Optional[distributional_ddm_evidence_log_entity] = field(default=None,repr=False)

    def validate(self): 
        if self.ID is None:
            raise Exception('log_detail_ID required')
        
        if self.evidence_log_entity is None:
            raise Exception('evidence_log_entity required')

        if self.final_answer_log_entity is None:
            raise Exception('final_answer_log_entity required')

        if self.final_answer_log_on_create is None:
            raise Exception('final_answer_log_on_create required')

        if self.token_count is None:
            raise Exception('token count required')

        if self.accuracy is None:
            raise Exception('accuracy required')

        if self.compared_final_answer != self.final_answer_log_entity.compared_final_answer:
                raise Exception('final answer is not equal')

    def add_partial_prompt_list_on_create(self, tokenizer, response, prompt, prompt_token_ids, number_of_evidence): 
        token_ids = response.token_ids 
        token_count = len(response.logprobs)
        base = token_count // number_of_evidence
        remainder = token_count % number_of_evidence
        
        # Changed: the lists were renamed to maps, so every step's prefix is stored under its
        # step number.  Appending to the old lists raised, and every step 0 response was dropped.
        self.partial_prompt_map[0] = prompt
        self.partial_prompt_tokens_map[0] = prompt_token_ids
        start = 0
        for i in range(1, number_of_evidence):
            group_size = base + (1 if i < remainder else 0)
            partial_prompt_tokens_list = prompt_token_ids + list(token_ids[:start + group_size])
            partial_prompt = tokenizer.decode(partial_prompt_tokens_list, skip_special_tokens=True)

            self.partial_prompt_map[i] = partial_prompt
            self.partial_prompt_tokens_map[i] = partial_prompt_tokens_list
            
            start += group_size

    def add_partial_prompt_list(self, tokenizer, response, prompt_token_ids, start_evidence_number, number_of_evidence): 
        new_number_of_evidence = number_of_evidence - start_evidence_number
        
        token_ids = response.token_ids 
        token_count = len(response.logprobs)
        base = token_count // new_number_of_evidence
        remainder = token_count % new_number_of_evidence
        
        start = 0
        for i in range(1, new_number_of_evidence):
            group_size = base + (1 if i < remainder else 0)
            partial_prompt_tokens_list = prompt_token_ids + list(token_ids[:start + group_size])
            partial_prompt = tokenizer.decode(partial_prompt_tokens_list, skip_special_tokens=True)

            self.partial_prompt_map[start_evidence_number + i] = partial_prompt
            self.partial_prompt_tokens_map[start_evidence_number + i] = partial_prompt_tokens_list
            
            start += group_size

    def get_last_layer_representations_numpy(self) -> np.ndarray: 
        return np.array(json.loads(self.last_layer_representations),dtype=np.float64)
