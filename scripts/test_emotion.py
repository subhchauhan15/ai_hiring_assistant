from sentiment import analyze_emotion

if __name__ == '__main__':
    long_text = "hello " * 2000
    print('chars:', len(long_text))
    res = analyze_emotion(long_text)
    print('labels:', len(res))
    print(res[:3])
