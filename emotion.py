import os
import ssl
from transformers import pipeline

def predict_sentiment(text):
    # 1. 한국어 지원 감정 분석 파이프라인 로드
    # 다국어 BERT 모델을 기반으로 파인튜닝된 감정 분석 모델을 사용합니다.
    classifier = pipeline(
        "sentiment-analysis", 
        model="nlptown/bert-base-multilingual-uncased-sentiment"
    )
    
    # 2. 감정 예측 수행
    result = classifier(text)[0]
    
    # 3. 결과 해석 (해당 모델은 1~5성 별점으로 결과를 반환합니다)
    # 1~2성: 부정 / 3성: 중립 / 4~5성: 긍정
    label = result['label']
    score = result['score']
    
    # 별점 숫자만 추출 (예: '5 stars' -> 5)
    stars = int(label.split()[0])
    
    if stars >= 4:
        sentiment = "긍정 (Positive)"
    elif stars <= 2:
        sentiment = "부정 (Negative)"
    else:
        sentiment = "중립 (Neutral)"
    
    # 결과 출력
    print(f"입력 문장: '{text}'")
    print(f"분석 결과: {sentiment}")
    print(f"신뢰도 점수: {score:.2f} (별점: {label})")
    print("-" * 30)

# 코드 테스트
if __name__ == "__main__":
    ssl._create_default_https_context = ssl._create_unverified_context
    os.environ["CURL_CA_BUNDLE"] = ""
    # 요청하신 긍정 문장 테스트
    predict_sentiment("나는 행복해")
    
    # 부정 문장 테스트
    predict_sentiment("오늘 날씨도 안 좋고 너무 우울해")