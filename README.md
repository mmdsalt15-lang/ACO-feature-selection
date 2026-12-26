# ACO-feature-selection
انتخاب ویژگی با الگوریتم کلونی مورچه (ACO) و SVM برای تشخیص سرطان سینه با پایتون
<div dir="rtl">

# انتخاب ویژگی مبتنی بر بهینه‌سازی کلونی مورچه برای تشخیص سرطان سینه با SVM

**نویسنده:** محمد نورانی · **وابستگی:** دانشکده فنی حرفه ای باهنر / استاد فاطمه جوکار

## چکیده

انتخاب ویژگی می‌تواند مدل‌های یادگیری ماشین را ساده‌تر و تفسیرپذیرتر کند. در این پروژه یک روش پوششی (Wrapper) مبتنی بر بهینه‌سازی کلونی مورچه (ACO) برای انتخاب ویژگی پیاده‌سازی و با طبقه‌بند SVM روی دیتاست Wisconsin Diagnostic Breast Cancer ارزیابی شده است. در ۱۰ تقسیم تصادفی داده، روش پیشنهادی به‌طور میانگین ۱۱٫۳ ویژگی از ۳۰ ویژگی را نگه داشت. میانگین دقت تست آن ۹۶٫۶٪ و دقت مدل با همه ویژگی‌ها ۹۶٫۹٪ بود. بنابراین تعداد ویژگی‌ها حدود ۶۲٪ کاهش یافت، اما دقت بهبود پیدا نکرد.

## کلمات کلیدی

بهینه‌سازی کلونی مورچه، انتخاب ویژگی، ماشین بردار پشتیبان، سرطان سینه، الگوریتم فراابتکاری

## ۱. مقدمه

ویژگی‌های زائد یا همبسته، هزینه محاسبه و دشواری تفسیر مدل را بالا می‌برند [5]. برای $n$ ویژگی، $2^n - 1$ زیرمجموعه ناتهی وجود دارد که برای ۳۰ ویژگی بیش از یک میلیارد حالت است. به همین دلیل جستجوی کامل پرهزینه است و از روش‌های فراابتکاری استفاده می‌شود. هدف این پروژه ارائه پیاده‌سازی ساده و بازتولیدپذیر ACO برای این مسئله و سنجش منصفانه آن در برابر مدل پایه است.

## ۲. مرور ادبیات و پیشینه پژوهش

سیستم مورچه‌ها با الهام از رد فرومون مورچه‌های واقعی معرفی شد [1]. سیستم کلونی مورچه (ACS) قواعد انتخاب و به‌روزرسانی فرومون را بهبود داد [2]. الگوریتم MAX–MIN Ant System با محدود کردن مقدار فرومون از همگرایی زودرس جلوگیری می‌کند [3]. ایده کران‌گذاری در این پروژه از همین روش گرفته شده است.

در حوزه انتخاب ویژگی، روش‌ها معمولاً به سه دسته فیلتر، پوششی و توکار تقسیم می‌شوند [5]. ACO برای انتخاب ویژگی در دسته‌بندی متن [6] و در ترکیب با سازوکارهای جستجوی محلی [7] نیز به کار رفته است.

## ۳. روش پیشنهادی

### ۳.۱ نمایش راه‌حل

هر مورچه یک بردار دودویی به طول $n$ می‌سازد که انتخاب یا حذف هر ویژگی را نشان می‌دهد. احتمال انتخاب ویژگی $i$ برابر است با:

$$p_i = \frac{\tau_{i1}^{\alpha}\,\eta_{i1}^{\beta}}{\tau_{i0}^{\alpha}\,\eta_{i0}^{\beta} + \tau_{i1}^{\alpha}\,\eta_{i1}^{\beta}}$$

در این رابطه $\tau$ فرومون است. $\eta_{i1}$ اطلاعات متقابل نرمال‌شده ویژگی با برچسب در بازه $[0.1, 0.9]$ و $\eta_{i0} = 1 - \eta_{i1}$ است.

### ۳.۲ تابع برازندگی

$$F(S) = \text{Accuracy}_{CV}(S) - \lambda \frac{|S|}{n}$$

دقت با اعتبارسنجی متقاطع ۵ بخشی و فقط روی داده آموزش محاسبه می‌شود.

### ۳.۳ به‌روزرسانی فرومون

ابتدا فرومون تبخیر می‌شود: $\tau \leftarrow (1-\rho)\tau$. سپس بهترین مورچه همان تکرار و بهترین مورچه کل (نخبه‌گرایی)، هر کدام به اندازه برازندگی خود روی مسیرشان فرومون می‌گذارند. در پایان مقدار فرومون به بازه $[\tau_{min}, \tau_{max}]$ محدود می‌شود.

</div>

```mermaid
flowchart TD
    A[Train / Test split] --> B[Initialize pheromone and MI heuristic]
    B --> C[Ants build feature subsets]
    C --> D[Evaluate with 5-fold CV]
    D --> E[Evaporate, deposit, clip]
    E --> F{Max iterations?}
    F -- No --> C
    F -- Yes --> G[Evaluate best subset on test set]
```

<div dir="rtl">

## ۴. ارزیابی و نتایج

### ۴.۱ تنظیمات آزمایش

دیتاست [8] شامل ۵۶۹ نمونه (۲۱۲ بدخیم و ۳۵۷ خوش‌خیم) و ۳۰ ویژگی عددی است. داده با حفظ نسبت کلاس‌ها به ۷۵٪ آموزش و ۲۵٪ تست تقسیم شد. مدل SVM با هسته RBF و `C=1` است [4] و با کتابخانه scikit-learn پیاده شده است [9].

**جدول ۱: پارامترهای ACO**

| پارامتر | مقدار |
|---|---|
| تعداد مورچه / تکرار | 20 / 30 |
| α / β | 1 / 1 |
| نرخ تبخیر ρ | 0.2 |
| جریمه λ | 0.02 |
| بازه فرومون | [0.1, 5] |

### ۴.۲ اجرای اصلی (`random_state=42`)

**جدول ۲: مقایسه روی یک تقسیم**

| حالت | تعداد ویژگی | دقت CV (آموزش) | دقت تست |
|---|---|---|---|
| همه ویژگی‌ها | 30 | 96.7٪ | 97.9٪ |
| ACO | 9 | 98.4٪ | 95.8٪ |

ویژگی‌های انتخاب‌شده: `mean perimeter`، `mean compactness`، `mean concave points`، `radius error`، `worst radius`، `worst texture`، `worst perimeter`، `worst area`، `worst concave points`

</div>

![ACO convergence](aco_convergence.png)

<div dir="rtl">

### ۴.۳ پایداری روی ۱۰ تقسیم

**جدول ۳: میانگین ± انحراف معیار**

| حالت | تعداد ویژگی | دقت تست |
|---|---|---|
| همه ویژگی‌ها | 30 | 96.92 ± 1.05٪ |
| ACO | 11.3 ± 2.0 | 96.64 ± 1.57٪ |

روش ACO در ۲ تقسیم بهتر، در ۴ تقسیم برابر و در ۴ تقسیم ضعیف‌تر از مدل پایه بود.

### ۴.۴ بحث و محدودیت‌ها

- بالاتر بودن دقت CV نسبت به دقت تست در جدول ۲ نشان می‌دهد برازندگی خوش‌بینانه است، چون جستجو زیرمجموعه‌ها را بر اساس همین معیار انتخاب می‌کند.
- اطلاعات متقابل روی کل داده آموزش محاسبه می‌شود، نه درون هر بخش CV. داده تست در آن دخالتی ندارد.
- ارزیابی فقط روی یک دیتاست کوچک و یک طبقه‌بند انجام شده و آزمون معناداری آماری اجرا نشده است.
- مقایسه‌ای با روش‌های دیگر مانند GA، PSO یا RFE انجام نشده است.

## ۵. جمع‌بندی و نتیجه‌گیری

روش ACO توانست با حدود یک‌سوم ویژگی‌ها دقتی نزدیک به مدل کامل به دست آورد، هرچند میانگین دقت کمی پایین‌تر بود. این روش زمانی مفید است که سادگی و تفسیرپذیری مدل اهمیت داشته باشد. کارهای آینده شامل nested cross-validation، تنظیم هم‌زمان ابرپارامترهای SVM، آزمایش روی دیتاست‌های بزرگ‌تر و مقایسه با روش‌های دیگر است.

## اجرای کد

</div>

```bash
pip install -r requirements.txt
python aco_feature_selection.py   # Table 2 and convergence plot
python run_multi_seed.py          # Table 3
```

<div dir="rtl">

## ۶. منابع

</div>

1. Dorigo, M., Maniezzo, V., & Colorni, A. (1996). Ant system: Optimization by a colony of cooperating agents. *IEEE Transactions on Systems, Man, and Cybernetics, Part B*, 26(1), 29–41.
2. Dorigo, M., & Gambardella, L. M. (1997). Ant colony system: A cooperative learning approach to the traveling salesman problem. *IEEE Transactions on Evolutionary Computation*, 1(1), 53–66.
3. Stützle, T., & Hoos, H. H. (2000). MAX–MIN ant system. *Future Generation Computer Systems*, 16(8), 889–914.
4. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
5. Guyon, I., & Elisseeff, A. (2003). An introduction to variable and feature selection. *Journal of Machine Learning Research*, 3, 1157–1182.
6. Aghdam, M. H., Ghasem-Aghaee, N., & Basiri, M. E. (2009). Text feature selection using ant colony optimization. *Expert Systems with Applications*, 36(3), 6843–6853.
7. Kabir, M. M., Shahjahan, M., & Murase, K. (2012). A new hybrid ant colony optimization algorithm for feature selection. *Expert Systems with Applications*, 39(3), 3747–3763.
8. Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Proc. SPIE*, 1905, 861–870.
9. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
