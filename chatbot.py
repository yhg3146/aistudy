import os
import ssl
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# [이전 SSL 에러 방지용 설정]
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CURL_CA_BUNDLE"] = ""

def load_chatbot():
    # SKT에서 공개한 한국어 GPT2 모델과 토크나이저를 로드합니다.
    model_name = "skt/kogpt2-base-v2"
    
    print("챗봇 AI 모델을 로드 중입니다... (최초 1회 다운로드)")
    tokenizer = AutoTokenizer.from_pretrained(model_name, bos_token='</s>', eos_token='</s>', unk_token='<unk>', pad_token='<pad>', mask_token='<mask>')
    model = AutoModelForCausalLM.from_pretrained(model_name)
    print("로드가 완료되었습니다! 대화를 시작하세요. (종료하려면 '종료' 입력)")
    print("-" * 50)
    
    return model, tokenizer

def generate_answer(user_text, model, tokenizer):
    # 입력 문장 토큰화 및 텐서 변환
    input_ids = tokenizer.encode(user_text, return_tensors='pt')
    
    # AI 답변 생성 (파라미터 조절로 답변 품질 향상)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=50,          # 답변의 최대 길이
            num_return_sequences=1,
            no_repeat_ngram_size=2, # 같은 말 반복 방지
            do_sample=True,         # 확률 기반 샘플링 (더 자연스러운 문장 생성)
            top_k=50,               # 높은 확률 상위 50개 단어 사용
            top_p=0.92,             # 누적 확률 92% 내 단어 사용
            temperature=0.7,         # 창의성 조절 (낮을수록 정형화된 답변, 높을수록 창의적)
            pad_token_id=tokenizer.pad_token_id
        )
    
    # 생성된 토큰을 텍스트로 디코딩
    full_sentence = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    # GPT2의 특성상 입력 문장 뒤에 답변이 이어지므로, 입력 문장을 제외한 답변만 추출
    answer = full_sentence[len(user_text):].strip()
    
    # 만약 빈 답변이 나오거나 자연스럽지 않게 끊길 경우 처리
    if not answer:
        answer = "음... 무슨 말씀인지 잘 모르겠어요."
        
    return answer

# 메인 실행 루프
if __name__ == "__main__":
    model, tokenizer = load_chatbot()
    
    while True:
        user_input = input("나: ")
        if user_input.strip() == "종료":
            print("챗봇: 대화를 종료합니다. 좋은 하루 보내세요!")
            break
            
        if not user_input.strip():
            continue
            
        bot_answer = generate_answer(user_input, model, tokenizer)
        print(f"챗봇: {bot_answer}")
        print("-" * 50)