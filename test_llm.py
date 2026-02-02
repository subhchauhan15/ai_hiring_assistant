from conversation_flow import process_user_input
from utils import STAGE_TECH_STACK

state={'stage':STAGE_TECH_STACK,'candidate_data':{},'messages':[],'technical_questions':[],'current_tech_q_index':0}
msg='data science, ml , nlp , python , sql , analysis'
try:
    reply,new_state=process_user_input(state,msg)
    print('REPLY:', reply)
    print('TECH_Q_COUNT:', len(new_state.get('technical_questions', [])))
    print('SAMPLE_QS:', new_state.get('technical_questions')[:3])
except Exception as e:
    import traceback
    traceback.print_exc()
    print('ERROR:', e)
