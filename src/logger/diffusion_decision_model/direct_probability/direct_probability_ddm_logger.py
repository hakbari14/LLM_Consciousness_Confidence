from src.logger.logger import logger
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_entity import direct_probability_ddm_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_final_answer_log_entity import direct_probability_ddm_final_answer_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_evidence_log_entity import direct_probability_ddm_evidence_log_entity
from src.logger.diffusion_decision_model.direct_probability.direct_probability_ddm_log_detail_entity import direct_probability_ddm_log_detail_entity
import csv
import pandas as pd

class direct_probability_ddm_logger(logger):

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

    def load_logs_list(self) -> list[direct_probability_ddm_log_entity]:
        df_logs = pd.read_csv(self.get_log_file_name())
        df_final_answer = pd.read_csv(self.get_final_answer_log_file_name())
        df_evidences = pd.read_csv(self.get_evidence_log_file_name())
        df_samples = pd.read_csv(self.get_samples_log_file_name())

        log_list: list[direct_probability_ddm_log_entity] = []
        for _, a_row in df_logs.iterrows():
            log = direct_probability_ddm_log_entity()
            log.ID = a_row["ID"]
            log.sample_ID = a_row["Sample_ID"]
            log.problem_id = a_row["problem_id"]
            log.split = a_row["Split"]
            log.question = a_row["Question"]
            log.prompt = a_row["Prompt"]
            log.target = a_row["Target"]
            
            log.self_consistency_MV_confidence = a_row["Self_Consistency_MV_Confidence"]
            log.self_consistency_MV_final_answer = a_row["Self_Consistency_MV_Final_Answer"]
            log.self_consistency_MV_accuracy = a_row["Self_Consistency_MV_Accuracy"]
            
            e_subset = df_final_answer[df_final_answer["Log_Entity_ID"] == log.ID]
            for _, e_row in e_subset.iterrows():
                log_final_answer = direct_probability_ddm_final_answer_log_entity()
                log_final_answer.ID = e_row["ID"]
                log_final_answer.final_answer = a_row["Final_Answer"]
                log_final_answer.compared_final_answer = a_row["Compared_Final_Answer"]
                log_final_answer.accuracy = a_row["Accuracy"]
                log_final_answer.num_rollouts = a_row["Trajectory_Count"]
                log_final_answer.num_evidence = a_row["Number_Evidence"]
                log_final_answer.total_ig = a_row["Total_IG"]
                log_final_answer.mean_ig = a_row["Mean_IG"]
                log_final_answer.std_ig = a_row["Std_IG"]
                log_final_answer.max_ig = a_row["Max_IG"]
                log_final_answer.min_ig = a_row["Min_IG"]
                log_final_answer.ig_entropy = a_row["IG_Entropy"]
                log_final_answer.effective_number = a_row["Effective_Number"]
                log_final_answer.top_3_ig_ratio = a_row["Top_3_IG_Ratio"]
                log_final_answer.early_ig = a_row["Early_IG"]
                log_final_answer.middle_ig = a_row["Middle_IG"]
                log_final_answer.late_ig = a_row["Late_IG"]
                log_final_answer.ig_slope = a_row["IG_Slope"]
                log_final_answer.ig_variance = a_row["IG_Variance"]
                log_final_answer.negative_ig_ratio = a_row["Negative_IG_Ratio"]
                log_final_answer.ig_sign_changes = a_row["IG_Sign_Changes"]
                log_final_answer.linear_fit_r2 = a_row["Linear_Fit_R2"]
                log_final_answer.ig_autocorrelation_lag_1 = a_row["IG_Autocorrelation_Lag_1"]
                
                log_final_answer.log_entity = log
                log.add_final_answer_list(log_final_answer)

                s_subset = df_samples[(df_samples["Final_Answer_ID"] == log_final_answer.ID) & (df_samples["Log_Entity_ID"] == log.ID)]
                for _, s_row in s_subset.iterrows():
                    log_detail = direct_probability_ddm_log_detail_entity()
                    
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
                    log_final_answer.add_self_consistency_list(log_detail)
                    
                    b_subset = df_evidences[(df_evidences["Final_Answer_ID"] == log_final_answer.ID) & (df_evidences["Log_Entity_ID"] == log.ID) & (df_evidences["Log_Detail_ID"] == log_detail.ID)]
                    for _, b_row in b_subset.iterrows():
                        log_evidence = direct_probability_ddm_evidence_log_entity()
                        
                        log_evidence.evidence_number = b_row["Evidence_Number"]
                        log_evidence.log_detail = log_detail

                        log_evidence.final_answer_loss = b_row["Final_Answer_Loss"]
                        log_evidence.final_answer_loss_temperature_normalized = b_row["Final_Answer_Loss_Temperature_Normalized"]
                        log_evidence.evidence_gain_loss = b_row["Evidence_Gain_Loss"]
                        log_evidence.evidence_gain_loss_temperature_normalized = b_row["Evidence_Gain_Loss_Temperature_Normalized"]
                        log_evidence.token_count = b_row["Token_Count"]
                        log_evidence.text = b_row["Text"]
                    
            
            log_list.append(log)

        return log_list

    def convert_buffer(self):
        list = []
        for log in self.buffer:
            log: direct_probability_ddm_log_entity
            
            b = {
                'ID': log.ID,
                'Sample_ID': log.sample_ID,
                'problem_id': log.problem_id,
                'Split': log.split,
                'Question': log.question,
                'Prompt': log.prompt,
                'Target': log.target,
                'Final_Answer_Count': len(log.final_answer_list),
                'Self_Consistency_MV_Confidence': log.self_consistency_MV_confidence,
                'Self_Consistency_MV_Final_Answer': log.self_consistency_MV_final_answer,
                'Self_Consistency_MV_Accuracy': log.self_consistency_MV_accuracy,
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
                'Self_Consistency_MV_Confidence',
                'Self_Consistency_MV_Final_Answer',
                'Self_Consistency_MV_Accuracy',
                ]
        
    def convert_final_answer_buffer(self):
        list = []
        for log in self.buffer:
            log: direct_probability_ddm_log_entity
            
            for final_answer_log in log.final_answer_list:
                final_answer_log: direct_probability_ddm_final_answer_log_entity
                b = {
                    'Sample_ID': log.sample_ID,
                    'Log_Entity_ID': final_answer_log.log_entity.ID,
                    'Final_Answer_ID': final_answer_log.ID,
                    'Final_Answer': final_answer_log.final_answer,
                    'Compared_Final_Answer': final_answer_log.compared_final_answer,
                    'Accuracy': final_answer_log.accuracy,
                    'Trajectory_Count': final_answer_log.num_rollouts,
                    'Number_Evidence': final_answer_log.num_evidence,
                    'Total_IG': final_answer_log.total_ig,
                    'Mean_IG': final_answer_log.mean_ig,
                    'Std_IG': final_answer_log.std_ig,
                    'Max_IG': final_answer_log.max_ig,
                    'Min_IG': final_answer_log.min_ig,
                    'IG_Entropy': final_answer_log.ig_entropy,
                    'Effective_Number': final_answer_log.effective_number,
                    'Top_3_IG_Ratio': final_answer_log.top_3_ig_ratio,
                    'Early_IG': final_answer_log.early_ig,
                    'Middle_IG': final_answer_log.middle_ig,
                    'Late_IG': final_answer_log.late_ig,
                    'IG_Slope': final_answer_log.ig_slope,
                    'IG_Variance': final_answer_log.ig_variance,
                    'Negative_IG_Ratio': final_answer_log.negative_ig_ratio,
                    'IG_Sign_Changes': final_answer_log.ig_sign_changes,
                    'Linear_Fit_R2': final_answer_log.linear_fit_r2,
                    'IG_Autocorrelation_Lag_1': final_answer_log.ig_autocorrelation_lag_1,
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
                'Number_Evidence',
                'Total_IG',
                'Mean_IG',
                'Std_IG',
                'Max_IG',
                'Min_IG',
                'IG_Entropy',
                'Effective_Number',
                'Top_3_IG_Ratio',
                'Early_IG',
                'Middle_IG',
                'Late_IG',
                'IG_Slope',
                'IG_Variance',
                'Negative_IG_Ratio',
                'IG_Sign_Changes',
                'Linear_Fit_R2',
                'IG_Autocorrelation_Lag_1',
                ]

    def convert_evidence_buffer(self):
        list = []
        for log in self.buffer:
            log: direct_probability_ddm_log_entity
            
            for final_answer_log in log.final_answer_list:
                final_answer_log: direct_probability_ddm_final_answer_log_entity

                for log_detail in final_answer_log.self_consistency_list:
                    for _, evidence_log in log_detail.evidence_map.items():
                        evidence_log: direct_probability_ddm_evidence_log_entity
                        b = {
                            'Sample_ID': log.sample_ID,
                            'Log_Entity_ID': log.ID,
                            'Final_Answer_Log_ID': final_answer_log.ID,
                            'Final_Answer': final_answer_log.final_answer,
                            'Log_Detail_ID': log_detail.ID,
                            'Evidence_Number': evidence_log.evidence_number,
                            'Final_Answer_Loss': evidence_log.final_answer_loss,
                            'Final_Answer_Loss_Temperature_Normalized': evidence_log.final_answer_loss_temperature_normalized,
                            'Evidence_Gain_Loss': evidence_log.evidence_gain_loss,
                            'Evidence_Gain_Loss_Temperature_Normalized': evidence_log.evidence_gain_loss_temperature_normalized,
                            'Token_Count': evidence_log.token_count,
                            'Text': evidence_log.text,
                            }
                        list.append(b)
        return list

    def get_evidence_fieldnames(self):
        return [
                'Sample_ID',
                'Log_Entity_ID',
                'Final_Answer_Log_ID',
                'Final_Answer',
                'Log_Detail_ID',
                'Evidence_Number',
                'Final_Answer_Loss',
                'Final_Answer_Loss_Temperature_Normalized',
                'Evidence_Gain_Loss',
                'Evidence_Gain_Loss_Temperature_Normalized',
                'Token_Count',
                'Text',
                ]

    def convert_samples_buffer(self):
        list = []
        for log in self.buffer:
            log: direct_probability_ddm_log_entity
            
            for final_answer_log in log.final_answer_list:
                final_answer_log: direct_probability_ddm_final_answer_log_entity
                
                for sample_log in final_answer_log.self_consistency_list:
                    sample_log: direct_probability_ddm_log_detail_entity
                    b = {
                        'Sample_ID': log.sample_ID,
                        'ID': sample_log.ID,
                        'Log_Entity_ID': sample_log.final_answer_log_entity.log_entity.ID,
                        'Final_Answer_Log_ID': sample_log.final_answer_log_entity.ID,
                        'Final_Answer': sample_log.final_answer_log_entity.final_answer,
                        'Prompt': sample_log.prompt,
                        'Completion': sample_log.completion,
                        'Token_Count': sample_log.token_count,
                        'Final_Answer': sample_log.final_answer,
                        'Compared_Final_Answer': sample_log.compared_final_answer,
                        'Accuracy': sample_log.accuracy,
                        'Completion_Loss': sample_log.completion_loss,
                        'Sequence_Probability': sample_log.sequence_probability,
                        'Length_Normalized_Sequence_Probability': sample_log.length_normalized_sequence_probability,
                        'Mean_Entropy': sample_log.mean_entropy,
                        'Entropy': sample_log.entropy,
                        'Number_Evidence': sample_log.num_evidence,
                        'Total_IG': sample_log.total_ig,
                        'Mean_IG': sample_log.mean_ig,
                        'Std_IG': sample_log.std_ig,
                        'Max_IG': sample_log.max_ig,
                        'Min_IG': sample_log.min_ig,
                        'IG_Entropy': sample_log.ig_entropy,
                        'Effective_Number': sample_log.effective_number,
                        'Top_3_IG_Ratio': sample_log.top_3_ig_ratio,
                        'Early_IG': sample_log.early_ig,
                        'Middle_IG': sample_log.middle_ig,
                        'Late_IG': sample_log.late_ig,
                        'IG_Slope': sample_log.ig_slope,
                        'IG_Variance': sample_log.ig_variance,
                        'Negative_IG_Ratio': sample_log.negative_ig_ratio,
                        'IG_Sign_Changes': sample_log.ig_sign_changes,
                        'Linear_Fit_R2': sample_log.linear_fit_r2,
                        'IG_Autocorrelation_Lag_1': sample_log.ig_autocorrelation_lag_1,
                        'Last_Layer_Representations': sample_log.last_layer_representations,
                        }
                    list.append(b)
        return list

    def get_samples_fieldnames(self):
        return [
                'Sample_ID',
                'ID',
                'Log_Entity_ID',
                'Final_Answer_Log_ID',
                'Final_Answer',
                'Prompt',
                'Completion',
                'Token_Count',
                'Final_Answer',
                'Compared_Final_Answer',
                'Accuracy',
                'Completion_Loss',
                'Sequence_Probability',
                'Length_Normalized_Sequence_Probability',
                'Mean_Entropy',
                'Entropy',
                'Number_Evidence',
                'Total_IG',
                'Mean_IG',
                'Std_IG',
                'Max_IG',
                'Min_IG',
                'IG_Entropy',
                'Effective_Number',
                'Top_3_IG_Ratio',
                'Early_IG',
                'Middle_IG',
                'Late_IG',
                'IG_Slope',
                'IG_Variance',
                'Negative_IG_Ratio',
                'IG_Sign_Changes',
                'Linear_Fit_R2',
                'IG_Autocorrelation_Lag_1',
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

