import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report


# BANK MARKETING ANALYSIS

# Amaç:
# Müşteri davranışlarını analiz ederek deposit (vadeli hesap açma)
# üzerinde etkili faktörleri belirlemek ve pazarlama kampanyalarının
# etkinliğini artırabilecek içgörüler üretmek.


# DATA LOADING & PREPROCESSING

df = pd.read_csv("bank.csv")

# Target değişkenini sayısala çevirme
# yes = 1, no = 0
df["deposit_num"] = df["deposit"].map({"yes": 1, "no": 0})

# Yaş gruplarını oluşturma
df["age_group"] = pd.cut(
    df["age"],
    bins=[18, 30, 40, 50, 60, 1000],
    labels=["18-30", "30-40", "40-50", "50-60", "60+"]
)

# Campaign sayısını daha anlamlı gruplara ayırma
df["campaign_group"] = pd.cut(
    df["campaign"],
    bins=[0, 1, 3, 5, 100],
    labels=["1", "2-3", "4-5", "6+"]
)


# DATA OVERVIEW

# print(df.head())
# print(df.shape)
# print(df.columns)
# print(df.dtypes)
# print(df.isnull().sum())

print("Overall conversion rate:")
print(df["deposit_num"].mean())  # genel deposit oranı

print("\nDeposit distribution:")
print(df["deposit"].value_counts())
print(df["deposit"].value_counts(normalize=True))  # dataset dengeli mi kontrol


# AGE GROUP ANALYSIS

# Amaç:
# Yaş gruplarına göre deposit dönüşüm oranlarını incelemek
age_dep = df.groupby("age_group")["deposit"].value_counts(normalize=True).unstack()
print("\nAge group analysis:")
print(age_dep)


# 60+ yaş grubunda yes oranı en yüksek seviyededir.
# 40-50 yaş grubu daha düşük dönüşüm göstermektedir.
# Bu durum, ileri yaş segmentinin vadeli hesap ürünlerine daha yatkın olabileceğini göstermektedir.

age_dep["yes"].plot(kind="bar")
plt.title("Yaş Gruplarına Göre Deposit Oranı")
plt.ylabel("Oran")
plt.xlabel("Yaş Grubu")
plt.show()


# JOB ANALYSIS

# Amaç:
# Meslek gruplarına göre dönüşüm farklarını incelemek
job_dep = df.groupby("job")["deposit"].value_counts(normalize=True).unstack()
print("\nJob analysis:")
print(job_dep)


# Student segmenti en yüksek dönüşüm oranına sahiptir.
# Blue-collar segmenti ise en düşük performans gösteren gruplardan biridir.
# Bu fark, pazarlama stratejilerinde meslek bazlı segmentasyonun önemli olabileceğini göstermektedir.

job_dep["yes"].sort_values().plot(kind="barh")
plt.title("Mesleğe Göre Deposit Oranı")
plt.xlabel("Oran")
plt.show()


# AGE + JOB ANALYSIS

# Amaç:
# İki değişkeni birlikte inceleyerek güçlü segmentleri bulmak
age_job_dep = df.groupby(["age_group", "job"])["deposit"].value_counts(normalize=True).unstack()
print("\nAge + Job analysis:")
print(age_job_dep["yes"])

print("\nAge + Job counts:")
print(df.groupby(["age_group", "job"]).size())  # örneklem kontrolü


# 60+ yaş grubunda ve management gibi bazı meslek gruplarında dönüşüm oranı daha yüksektir.
# Bu kombinasyonlar, hedefli pazarlama kampanyaları için öncelikli segmentler olabilir.


# BALANCE ANALYSIS

# Amaç:
# Hesap bakiyesi ile deposit arasındaki ilişkiyi incelemek
print("\nBalance mean by deposit:")
print(df.groupby("deposit")["balance"].mean())

print("\nBalance median by deposit:")
print(df.groupby("deposit")["balance"].median())

balance_dep = df.groupby("deposit")["balance"].mean()
print("\nAverage balance by deposit:")
print(balance_dep)


# Deposit gerçekleştiren müşterilerin ortalama ve medyan bakiye düzeyi daha yüksektir.
# Bu durum, finansal gücü daha yüksek müşterilerin vadeli hesap ürünlerine daha yatkın olduğunu göstermektedir.

balance_dep.plot(kind="bar")
plt.title("Deposit Durumuna Göre Ortalama Bakiye")
plt.ylabel("Ortalama Bakiye")
plt.xlabel("Deposit")
plt.show()


# CAMPAIGN ANALYSIS

# Amaç:
# Kaç kez arandığı ile dönüşüm oranı arasındaki ilişkiyi incelemek
camp_dep = df.groupby("campaign")["deposit"].value_counts(normalize=True).unstack()
print("\nCampaign analysis:")
print(camp_dep.head(10))

camp_dep["yes"].plot()
plt.title("Number of Contacts vs Conversion Rate")
plt.xlabel("Campaign")
plt.ylabel("Yes Oranı")
plt.show()


# Campaign sayısı arttıkça dönüşüm oranı genel olarak düşmektedir.
# Ancak bu durum doğrudan "fazla aramak kötüdür" anlamına gelmez.
# Daha olası yorum, tekrar tekrar aranan müşterilerin zaten daha düşük potansiyelli olmasıdır.


# CAMPAIGN GROUP ANALYSIS

# Amaç:
# Campaign değerlerini daha okunabilir gruplar halinde incelemek
campaign_group_dep = df.groupby("campaign_group")["deposit"].value_counts(normalize=True).unstack()
print("\nCampaign group analysis:")
print(campaign_group_dep)


# En yüksek performans 1 kez aranan müşterilerde görülmektedir.
# Bu durum, yüksek potansiyelli müşterilerin genellikle erken aşamada dönüş yaptığını düşündürmektedir.


# DURATION ANALYSIS

# Amaç:
# Görüşme süresi ile deposit arasındaki ilişkiyi incelemek
duration_dep = df.groupby("deposit")["duration"].mean()
print("\nDuration by deposit:")
print(duration_dep)

duration_dep.plot(kind="bar")
plt.title("Deposit Durumuna Göre Ortalama Görüşme Süresi")
plt.ylabel("Ortalama Süre")
plt.xlabel("Deposit")
plt.show()


# Deposit gerçekleştiren müşterilerin görüşme süreleri belirgin şekilde daha uzundur.
# Bu durum güçlü bir pozitif ilişki gösterir.
# Ancak duration, görüşme sonrası oluşan bir bilgi olduğu için modelleme açısından data leakage riski taşır.


# PREVIOUS CAMPAIGN OUTCOME ANALYSIS

# Amaç:
# Önceki kampanya sonucunun mevcut dönüşüm üzerindeki etkisini incelemek
pout = df.groupby("poutcome")["deposit"].value_counts(normalize=True).unstack()
print("\nPrevious campaign outcome analysis:")
print(pout)

pout["yes"].plot(kind="bar")
plt.title("Previous Campaign Outcome vs Conversion Rate")
plt.ylabel("Yes Oranı")
plt.xlabel("Poutcome")
plt.show()


# Önceki kampanyalarda success sonucu olan müşteriler, yeni kampanyalarda da en yüksek dönüşüm oranına sahiptir.
# Unknown kategorisi "işe yaramaz" değildir; daha önce kampanyaya dahil edilmemiş geniş bir müşteri havuzunu temsil eder.


# POUTCOME + CAMPAIGN GROUP ANALYSIS

# Amaç:
# Önceki kampanya sonucu ile arama sıklığını birlikte değerlendirmek
pout_campaign = df.groupby(["poutcome", "campaign_group"])["deposit"].value_counts(normalize=True).unstack()
print("\nPoutcome + Campaign group analysis:")
print(pout_campaign["yes"])


# Daha önce başarılı olmuş müşterilerde düşük campaign seviyesinde bile yüksek dönüşüm görülmektedir.
# Tekrarlanan aramalar ise çoğu zaman düşük potansiyelli müşterilere yönelmektedir.


# CORRELATION ANALYSIS

# Amaç:
# Sayısal değişkenlerin deposit ile ilişkisini ölçmek
num_cols = df.select_dtypes(include="number")
corr = num_cols.corr()["deposit_num"].sort_values()

print("\nCorrelation with deposit_num:")
print(corr)


# Duration en yüksek pozitif ilişkiye sahiptir.
# Campaign negatif ilişki göstermektedir.
# Balance ve age gibi değişkenler de belirli düzeyde katkı sunmaktadır.


# MODELING


X = df.drop(["deposit", "deposit_num","duration"], axis=1)
y = df["deposit_num"]
X = pd.get_dummies(X, drop_first=True)
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
# Logistic Regression modeli kullanılarak müşterilerin deposit yapma olasılığı tahmin edilmiştir.
# Model yaklaşık %81 doğruluk oranı ile çalışmaktadır.





# FINAL 

# 1. 60+ yaş grubundaki müşteriler en yüksek deposit dönüşüm oranına sahiptir.
# Bu durum, ileri yaş segmentinin vadeli ürünlere daha yatkın olduğunu göstermektedir.

# 2. Student segmenti en yüksek dönüşümü gösterirken, blue-collar segmenti daha düşük performans sergilemektedir.
# Bu farklılık, pazarlama stratejilerinde meslek bazlı segmentasyonun önemini ortaya koymaktadır.

# 3. Yaş ve meslek kombinasyonları birlikte incelendiğinde,
# özellikle 60+ ve belirli meslek gruplarının güçlü müşteri segmentleri olduğu görülmektedir.

# 4. Deposit gerçekleştiren müşterilerin ortalama ve medyan bakiye düzeyleri daha yüksektir.
# Bu durum, finansal gücü yüksek müşterilerin daha yüksek dönüşüm potansiyeline sahip olduğunu göstermektedir.

# 5. Campaign (arama sayısı) arttıkça dönüşüm oranının genel olarak düştüğü gözlemlenmiştir.
# Bu durum, düşük potansiyelli müşterilere yapılan tekrar temasları işaret edebilir.

# 6. Görüşme süresi (duration) ile dönüşüm arasında güçlü bir pozitif ilişki bulunmuştur.
# Ancak bu değişken, işlem sonrası oluştuğu için modelleme aşamasında dikkatli değerlendirilmelidir (data leakage riski).

# 7. Önceki kampanyalarda başarılı (success) olan müşteriler,
# yeni kampanyalarda da en yüksek dönüşüm oranına sahiptir.

# 8. Genel olarak, yüksek dönüşüm oranı arama sayısından çok müşteri potansiyeli ile ilişkilidir.
# Bu nedenle, hedefli müşteri seçimi kampanya başarısı açısından kritik öneme sahiptir.

# 9. Logistic Regression modeli yaklaşık %81 doğruluk oranı ile çalışmış olup,
# müşteri davranışlarını tahmin etmede anlamlı bir performans göstermiştir.