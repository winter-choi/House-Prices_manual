import pandas as pd
import numpy as np

# 1. 데이터 로드 및 전처리
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# [수정] 로그 변환 적용: 집값의 치우침(Skewness)을 해결합니다.
y_train_orig = train['SalePrice'].values.reshape(-1, 1)
y_log = np.log1p(y_train_orig) # log(1+x) 변환

# [추정] 사용할 변수 확장 (숫자 + 글자)
numeric_features = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt']
categorical_features = ['MSZoning', 'Neighborhood'] # 영향력이 큰 글자 데이터 추가

# [수정] 글자 데이터를 숫자(0과 1)로 변환 (One-Hot Encoding)
# train과 test를 합쳐서 인코딩해야 컬럼 수가 일치합니다.
all_data = pd.concat((train[numeric_features + categorical_features],
                      test[numeric_features + categorical_features]))
all_data = pd.get_dummies(all_data) # 글자 데이터를 0, 1로 변환
all_data = all_data.fillna(all_data.mean()) # 결측치를 평균으로 채움

# 데이터 다시 분리
X_train_raw = all_data[:len(train)].values.astype(float)  #.astype(float)를 추가하여 True/False나 기타 객체 타입을 모두 숫자로 바꿉니다.
X_test_raw = all_data[len(train):].values.astype(float)

# [중요] y_log도 확실하게 float 타입인지 확인합니다.
y_log = np.log1p(train['SalePrice'].values.reshape(-1, 1)).astype(float)

# [중요] 데이터 스케일링 (수동 모델은 필수)
X_min = X_train_raw.min(axis=0)
X_max = X_train_raw.max(axis=0)
# 분모가 0이 되는 것을 방지하기 위해 아주 작은 값(1e-9)을 더함
X_train_scaled = (X_train_raw - X_min) / (X_max - X_min + 1e-9)
X_test_scaled = (X_test_raw - X_min) / (X_max - X_min + 1e-9)

# 2. 파라미터 초기화
n_samples, n_features = X_train_scaled.shape
W = np.zeros((n_features, 1))
b = 0
lr = 0.1 
epochs = 3000 # 변수가 늘어났으므로 학습 횟수를 조금 늘림

# 3. 직접 구현한 학습 루프 (Gradient Descent)
for i in range(epochs):
    y_pred = np.dot(X_train_scaled, W) + b
    
    # 미분값 계산
    dw = (1/n_samples) * np.dot(X_train_scaled.T, (y_pred - y_log))
    db = (1/n_samples) * np.sum(y_pred - y_log)
    
    # 업데이트
    W -= lr * dw
    b -= lr * db
    
    if i % 500 == 0:
        loss = np.mean((y_pred - y_log)**2)
        print(f"Epoch {i}, Loss(MSE on Log): {loss:.6f}")

# 4. 예측 및 역변환
test_pred_log = np.dot(X_test_scaled, W) + b 

# [수정] 로그의 역변환 적용: exp(x) - 1
final_predictions = np.expm1(test_pred_log)

# 제출 파일 생성
submission = pd.DataFrame({
    'Id': test['Id'],
    'SalePrice': final_predictions.flatten()
})
submission.to_csv('my_submission_v3.csv', index=False)
print("\n[완료] 로그변환 + 범주형 추가 모델! my_submission_v3.csv")