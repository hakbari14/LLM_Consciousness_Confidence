from __future__ import annotations
from src.logger.log_entity import log_entity
from dataclasses import dataclass, field
from typing import Optional, List
import random
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_final_answer_log_entity import direct_probability_ddm_final_answer_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_evidence_log_entity import direct_probability_ddm_evidence_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_detail_entity import direct_probability_ddm_log_detail_entity

@dataclass
class direct_probability_ddm_log_entity(log_entity):

    x: Optional[dict] = None
    final_answer_list: List[direct_probability_ddm_final_answer_log_entity] = field(default_factory=list)

    self_consistency_MV_confidence : Optional[float] = 0.0
    self_consistency_MV_final_answer : Optional[str] = None
    self_consistency_MV_accuracy : Optional[bool] = None

    def add_final_answer_list(self, final_answer_log: direct_probability_ddm_final_answer_log_entity):
        self.final_answer_list.append(final_answer_log)

    def find_or_create_final_answer_log(self, final_answer: str, compared_final_answer: str, accuracy: bool) -> direct_probability_ddm_final_answer_log_entity:
        result = list(filter(lambda x: x.compared_final_answer == compared_final_answer , self.final_answer_list))
        
        if len(result) == 1:
            return result[0]
        
        final_answer_log = direct_probability_ddm_final_answer_log_entity()
        final_answer_log.ID = self.get_next_final_answer_log_ID() 
        final_answer_log.final_answer = final_answer 
        final_answer_log.compared_final_answer = compared_final_answer 
        final_answer_log.accuracy = accuracy 
        final_answer_log.log_entity = self 
        self.add_final_answer_list(final_answer_log)
        return final_answer_log

    def find_final_answer_log(self, compared_final_answer: str) -> direct_probability_ddm_final_answer_log_entity:
        result = list(filter(lambda x: x.compared_final_answer == compared_final_answer , self.final_answer_list))
        return result[0] if len(result) == 1 else None

    def find_final_answer_log_by_ID(self, ID: int) -> direct_probability_ddm_final_answer_log_entity:
        result = list(filter(lambda x: x.ID == ID , self.final_answer_list))
        return result[0] if len(result) == 1 else None

    def validate(self): 
        super().validate()

        if self.x is None:
            raise Exception('data x is required')
        
        if self.final_answer_list is None or len(self.final_answer_list) == 0:
            raise Exception('final answer list empty')

        for e in self.final_answer_list: 
            e.validate()

    def get_next_final_answer_log_ID(self) -> int: 
        return max(
            (x.ID for x in self.final_answer_list),
            default=-1
        ) + 1

    def get_next_log_detail_ID(self) -> int: 
        return max(
            x.ID
            for final_answer_log in self.final_answer_list
            for x in final_answer_log.self_consistency_list
        ) + 1
