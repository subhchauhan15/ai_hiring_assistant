import sys
import pathlib
# Ensure repo root is on sys.path so local modules can be imported when running from scripts/
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sentiment import analyze_conversation


def run_test_case(messages, name):
    print('\n== Test:', name)
    try:
        res = analyze_conversation(messages)
        print('overall_emotion:', res.get('overall_emotion'))
        print('overall_scores_count:', len(res.get('overall_scores', [])))
        print('message_emotions_count:', len(res.get('message_emotions', [])))
        print('sample_message_emotions:', res.get('message_emotions')[:2])
    except Exception as e:
        print('ERROR:', e)


if __name__ == '__main__':
    long_msg = 'hello ' * 2000
    run_test_case([{'role': 'user', 'content': long_msg}], 'single_long_message')

    many_msgs = [{'role': 'user', 'content': 'hello ' * 300} for _ in range(30)]
    run_test_case(many_msgs, 'many_medium_messages')

    empty_msgs = []
    run_test_case(empty_msgs, 'empty_messages')
