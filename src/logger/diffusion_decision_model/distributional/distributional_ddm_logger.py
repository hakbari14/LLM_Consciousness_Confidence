from src.logger.logger import logger
from src.logger.diffusion_decision_model.distributional.distributional_ddm_log_entity import distributional_ddm_log_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_final_answer_log_entity import distributional_ddm_final_answer_log_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_evidence_log_entity import distributional_ddm_evidence_log_entity
from src.logger.diffusion_decision_model.distributional.distributional_ddm_log_detail_entity import distributional_ddm_log_detail_entity
import csv
import pandas as pd

class distributional_ddm_logger(logger):

    def __init__(self, log_file_name) -> None:
        super().__init__(log_file_name)
        self.final_answer_log_file_name = log_file_name.replace('.csv', '_finalanswer.csv')
        self.samples_log_file_name = log_file_name.replace('.csv', '_samples.csv')
        self.evidence_log_file_name = log_file_name.replace('.csv', '_evidence.csv')

    def validate_log(self, log):
        # A sample whose final answer could not be parsed never gets self-consistency
        # continuations, so strict validation would raise and abort the whole write.
        # Keep the row and report it instead of losing the run.
        try:
            super().validate_log(log)
        except Exception as e:
            print(f"[WARN] validation failed for log ID={getattr(log, 'ID', None)}: {e}")

    def write_attachments(self):
        super().write_attachments()
        self.write_final_answer_to_log_file()
        self.write_evidence_to_log_file()
        self.write_samples_to_log_file()

    def write_final_answer_to_log_file(self):
        if len(self.buffer) == 0:
            return

        self.create_and_prepare(self.final_answer_log_file_name, self.get_final_answer_fieldnames())
        try:
            with open(self.final_answer_log_file_name, "a", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames = self.get_final_answer_fieldnames())
                writer.writerows(self.convert_final_answer_buffer())
                csvfile.close()
        except Exception as e:
            print(f"[WARN] Could not logs to CSV: {e}")

    def write_samples_to_log_file(self):
        if len(self.buffer) == 0:
            return

        self.create_and_prepare(self.samples_log_file_name, self.get_samples_fieldnames())
        try:
            with open(self.samples_log_file_name, "a", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames = self.get_samples_fieldnames())
                writer.writerows(self.convert_samples_buffer())
                csvfile.close()
        except Exception as e:
            print(f"[WARN] Could not logs to CSV: {e}")

    def write_evidence_to_log_file(self):
        if len(self.buffer) == 0:
            return

        self.create_and_prepare(self.evidence_log_file_name, self.get_evidence_fieldnames())
        try:
            with open(self.evidence_log_file_name, "a", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames = self.get_evidence_fieldnames())
                writer.writerows(self.convert_evidence_buffer())
                csvfile.close()
        except Exception as e:
            print(f"[WARN] Could not logs to CSV: {e}")

    def load_logs_list(self) -> list[distributional_ddm_log_entity]:
        df_logs = pd.read_csv(self.get_log_file_name())
        df_final_answer = pd.read_csv(self.get_final_answer_log_file_name())
        df_evidences = pd.read_csv(self.get_evidence_log_file_name())
        df_samples = pd.read_csv(self.get_samples_log_file_name())

        log_list: list[distributional_ddm_log_entity] = []
        for _, a_row in df_logs.iterrows():
            log = distributional_ddm_log_entity()
            log.ID = a_row["ID"]
            log.sample_ID = a_row["Sample_ID"]
            log.problem_id = a_row["problem_id"]
            log.split = a_row["Split"]
            log.question = a_row["Question"]
            log.prompt = a_row["Prompt"]
            log.target = a_row["Target"]
            
            log.self_consistency_MV_confidence_evidence_0 = a_row["Self_Consistency_MV_Confidence_Evidence_0"]
            log.self_consistency_MV_final_answer_evidence_0 = a_row["Self_Consistency_MV_Final_Answer_Evidence_0"]
            log.self_consistency_MV_accuracy_evidence_0 = a_row["Self_Consistency_MV_Accuracy_Evidence_0"]

            log.self_consistency_MV_confidence_evidence_last = a_row["Self_Consistency_MV_Confidence_Evidence_Last"]
            log.self_consistency_MV_final_answer_evidence_last = a_row["Self_Consistency_MV_Final_Answer_Evidence_Last"]
            log.self_consistency_MV_accuracy_evidence_last = a_row["Self_Consistency_MV_Accuracy_Evidence_Last"]
            
            e_subset = df_final_answer[df_final_answer["Log_Entity_ID"] == log.ID]
            for _, e_row in e_subset.iterrows():
                log_final_answer = distributional_ddm_final_answer_log_entity()
                log_final_answer.ID = e_row["ID"]
                log_final_answer.final_answer = a_row["Final_Answer"]
                log_final_answer.compared_final_answer = a_row["Compared_Final_Answer"]
                log_final_answer.accuracy = a_row["Accuracy"]
                log_final_answer.log_entity = log
                log.add_final_answer_list(log_final_answer)

                b_subset = df_evidences[(df_evidences["Final_Answer_ID"] == log_final_answer.ID) & (df_evidences["Log_Entity_ID"] == log.ID)]
                for _, b_row in b_subset.iterrows():
                    log_evidence = distributional_ddm_evidence_log_entity()
                    
                    log_evidence.ID = b_row["Evidence_ID"]
                    log_evidence.number = b_row["Number"]
                    
                    log_evidence.final_answer_log_entity = log_final_answer
                    log_final_answer.add_evidence_list(log_evidence)

                    log_evidence.final_answer_prob = b_row["Final_Answer_Prob"]
                    log_evidence.cross_answer_attraction = b_row["Cross_Answer_Attraction"]
                    log_evidence.evidence_gain = b_row["Evidence_Gain"]
                    log_evidence.attraction_gain = b_row["Attraction_Gain"]
                
                s_subset = df_samples[(df_samples["Final_Answer_ID"] == log_final_answer.ID) & (df_samples["Log_Entity_ID"] == log.ID)]
                for _, s_row in s_subset.iterrows():
                    log_detail = distributional_ddm_log_detail_entity()
                    
                    log_detail.ID = s_row["ID"]
                    
                    log_detail.prompt = s_row["Prompt"]
                    log_detail.completion = s_row["Completion"]
                    log_detail.token_count = s_row["Token_Count"]
                    log_detail.original_final_answer = s_row["Original_Final_Answer"]
                    log_detail.final_answer = s_row["Final_Answer"]
                    log_detail.compared_final_answer = s_row["Compared_Final_Answer"]
                    log_detail.accuracy = s_row["Accuracy"]
                    
                    log_detail.completion_loss = s_row["Completion_Loss"]
                    log_detail.sequence_probability = s_row["Sequence_Probability"]
                    log_detail.length_normalized_sequence_probability = s_row["Length_Normalized_Sequence_Probability"]
                    log_detail.mean_entropy = s_row["Mean_Entropy"]
                    log_detail.completion_loss = s_row["Entropy"]

                    log_detail.last_layer_representations = s_row["Last_Layer_Representations"]
                    log_detail.get_last_layer_representations_numpy()
                    
                    log_detail.final_answer_log_entity = log_final_answer
                    log_detail.evidence_log_entity = log_final_answer.find_evidence_log(s_row["Evidence_Number"])
                    log_final_answer.add_self_consistency_list(log_detail)
            
            log_list.append(log)

        return log_list

    def convert_buffer(self):
        list = []
        for log in self.buffer:
            log: distributional_ddm_log_entity
            
            b = {
                'ID': log.ID,
                'Sample_ID': log.sample_ID,
                'problem_id': log.problem_id,
                'Split': log.split,
                'Question': log.question,
                'Prompt': log.prompt,
                'Target': log.target,
                'Final_Answer_Count': len(log.final_answer_list),
                'Self_Consistency_MV_Confidence_Evidence_0': log.self_consistency_MV_confidence_evidence_0,
                'Self_Consistency_MV_Final_Answer_Evidence_0': log.self_consistency_MV_final_answer_evidence_0,
                'Self_Consistency_MV_Accuracy_Evidence_0': log.self_consistency_MV_accuracy_evidence_0,
                'Self_Consistency_MV_Confidence_Evidence_Last': log.self_consistency_MV_confidence_evidence_last,
                'Self_Consistency_MV_Final_Answer_Evidence_Last': log.self_consistency_MV_final_answer_evidence_last,
                'Self_Consistency_MV_Accuracy_Evidence_Last': log.self_consistency_MV_accuracy_evidence_last,
                }
            list.append(b)
        return list

    def get_fieldnames(self):
        return [
                'ID',
                'Sample_ID',
                'problem_id',
                'Split',
                'Question',
                'Prompt',
                'Target',
                'Final_Answer_Count',
                'Self_Consistency_MV_Confidence_Evidence_0',
                'Self_Consistency_MV_Final_Answer_Evidence_0',
                'Self_Consistency_MV_Accuracy_Evidence_0',
                'Self_Consistency_MV_Confidence_Evidence_Last',
                'Self_Consistency_MV_Final_Answer_Evidence_Last',
                'Self_Consistency_MV_Accuracy_Evidence_Last',
                ]
        
    def convert_final_answer_buffer(self):
        list = []
        for log in self.buffer:
            log: distributional_ddm_log_entity
            
            for final_answer_log in log.final_answer_list:
                final_answer_log: distributional_ddm_final_answer_log_entity
                b = {
                    'Sample_ID': log.sample_ID,
                    'Log_Entity_ID': final_answer_log.log_entity.ID,
                    'Final_Answer_ID': final_answer_log.ID,
                    'Final_Answer': final_answer_log.final_answer,
                    'Compared_Final_Answer': final_answer_log.compared_final_answer,
                    'Accuracy': final_answer_log.accuracy,
                    'Trajectory_Count': len(final_answer_log.self_consistency_list),
                    }
                list.append(b)
        return list

    def get_final_answer_fieldnames(self):
        return [
                'Sample_ID',
                'Log_Entity_ID',
                'Final_Answer_ID',
                'Final_Answer',
                'Compared_Final_Answer',
                'Accuracy',
                'Trajectory_Count',
                ]

    def convert_evidence_buffer(self):
        list = []
        for log in self.buffer:
            log: distributional_ddm_log_entity
            
            for final_answer_log in log.final_answer_list:
                final_answer_log: distributional_ddm_final_answer_log_entity

                for evidence_log in final_answer_log.evidence_list:
                    evidence_log: distributional_ddm_evidence_log_entity
                    b = {
                        'Sample_ID': log.sample_ID,
                        'Log_Entity_ID': evidence_log.final_answer_log_entity.log_entity.ID,
                        'Final_Answer_Log_ID': evidence_log.final_answer_log_entity.ID,
                        'Final_Answer': evidence_log.final_answer_log_entity.final_answer,
                        'Evidence_ID': evidence_log.ID,
                        'Evidence_Number': evidence_log.number,
                        'Final_Answer_Prob': evidence_log.final_answer_prob,
                        'Cross_Answer_Attraction': evidence_log.cross_answer_attraction,
                        'Evidence_Gain': evidence_log.evidence_gain,
                        'Attraction_Gain': evidence_log.attraction_gain,
                        # Added: computed every step but never written, so the loss features were lost.
                        'Final_Answer_Loss': evidence_log.final_answer_loss,
                        'Evidence_Gain_Loss': evidence_log.evidence_gain_loss,
                        }
                    list.append(b)
        return list

    def get_evidence_fieldnames(self):
        return [
                'Sample_ID',
                'Log_Entity_ID',
                'Final_Answer_Log_ID',
                'Final_Answer',
                'Evidence_ID',
                'Evidence_Number',
                'Final_Answer_Prob',
                'Cross_Answer_Attraction',
                'Evidence_Gain',
                'Attraction_Gain',
                'Final_Answer_Loss',
                'Evidence_Gain_Loss',
                ]

    def convert_samples_buffer(self):
        list = []
        for log in self.buffer:
            log: distributional_ddm_log_entity
            
            for final_answer_log in log.final_answer_list:
                final_answer_log: distributional_ddm_final_answer_log_entity
                
                for sample_log in final_answer_log.self_consistency_list:
                    sample_log: distributional_ddm_log_detail_entity
                    b = {
                        'Sample_ID': log.sample_ID,
                        'ID': sample_log.ID,
                        'Final_Answer_Log_ID': sample_log.final_answer_log_entity.ID,
                        'Log_Entity_ID': sample_log.final_answer_log_entity.log_entity.ID,
                        'Evidence_ID': sample_log.evidence_log_entity.ID,
                        'Prompt': sample_log.prompt,
                        'Completion': sample_log.completion,
                        'Token_Count': sample_log.token_count,
                        'Final_Answer': sample_log.final_answer,
                        'Compared_Final_Answer': sample_log.compared_final_answer,
                        'Final_Answer_On_Create': sample_log.final_answer_log_on_create.final_answer,
                        'Accuracy': sample_log.accuracy,
                        'Completion_Loss': sample_log.completion_loss,
                        'Sequence_Probability': sample_log.sequence_probability,
                        'Length_Normalized_Sequence_Probability': sample_log.length_normalized_sequence_probability,
                        'Mean_Entropy': sample_log.mean_entropy,
                        'Entropy': sample_log.entropy,
                        'Last_Layer_Representations': sample_log.last_layer_representations,
                        }
                    list.append(b)
        return list

    def get_samples_fieldnames(self):
        return [
                'Sample_ID',
                'ID',
                'Final_Answer_Log_ID',
                'Log_Entity_ID',
                'Evidence_ID',
                'Prompt',
                'Completion',
                'Token_Count',
                'Final_Answer',
                'Compared_Final_Answer',
                'Final_Answer_On_Create',
                'Accuracy',
                'Completion_Loss',
                'Sequence_Probability',
                'Length_Normalized_Sequence_Probability',
                'Mean_Entropy',
                'Entropy',
                'Last_Layer_Representations',
                ]


    def get_samples_log_file_name(self) -> str:
        return self.samples_log_file_name

    def set_samples_log_file_name(self, value : str) -> None:
        self.samples_log_file_name = value

    def get_evidence_log_file_name(self) -> str:
        return self.evidence_log_file_name

    def get_final_answer_log_file_name(self) -> str:
        return self.final_answer_log_file_name

    def set_evidence_log_file_name(self, value : str) -> None:
        self.evidence_log_file_name = value

