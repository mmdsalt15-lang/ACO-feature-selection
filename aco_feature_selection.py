"""
انتخاب ویژگی با الگوریتم کلونی مورچه (ACO)
دیتاست: Breast Cancer Wisconsin  |  مدل: SVM
نیازمندی‌ها: pip install numpy scikit-learn matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42


def make_model():
    # استانداردسازی داخل pipeline است تا نشت داده در CV رخ ندهد
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))


class ACOFeatureSelector:
    """
    هر مورچه برای هر ویژگی تصمیم می‌گیرد: انتخاب (1) یا حذف (0).
    tau[i, d] مقدار فرومون تصمیم d برای ویژگی i است.
    """

    def __init__(self, n_ants=20, n_iter=30, alpha=1.0, beta=1.0,
                 rho=0.2, penalty=0.02, tau_min=0.1, tau_max=5.0, seed=SEED):
        self.n_ants = n_ants      # تعداد مورچه‌ها
        self.n_iter = n_iter      # تعداد تکرار
        self.alpha = alpha        # اهمیت فرومون
        self.beta = beta          # اهمیت اطلاعات اکتشافی (heuristic)
        self.rho = rho            # نرخ تبخیر
        self.penalty = penalty    # جریمه تعداد ویژگی
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.rng = np.random.default_rng(seed)
        self._cache = {}

    def _fitness(self, mask):
        if not mask.any():
            return 0.0
        key = mask.tobytes()
        if key not in self._cache:
            acc = cross_val_score(make_model(), self.X[:, mask], self.y, cv=self.cv).mean()
            self._cache[key] = acc - self.penalty * mask.sum() / mask.size
        return self._cache[key]

    def fit(self, X, y):
        self.X, self.y = X, y
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        self._cache = {}
        n = X.shape[1]

        # heuristic: اطلاعات متقابل (Mutual Information) هر ویژگی با برچسب
        mi = mutual_info_classif(X, y, random_state=SEED)
        mi = 0.1 + 0.8 * (mi - mi.min()) / (np.ptp(mi) + 1e-12)
        eta = np.column_stack([1 - mi, mi])   # [حذف، انتخاب]

        tau = np.ones((n, 2))
        self.best_mask_, self.best_fit_ = None, -np.inf
        self.history_ = []

        for it in range(self.n_iter):
            # ساخت راه‌حل توسط مورچه‌ها
            score = (tau ** self.alpha) * (eta ** self.beta)
            p_select = score[:, 1] / score.sum(axis=1)
            ants = self.rng.random((self.n_ants, n)) < p_select
            fits = np.array([self._fitness(a) for a in ants])

            i_best = fits.argmax()
            if fits[i_best] > self.best_fit_:
                self.best_fit_, self.best_mask_ = fits[i_best], ants[i_best].copy()

            # تبخیر فرومون
            tau *= (1 - self.rho)
            # واریز فرومون: بهترین مورچه این تکرار + بهترین کل (elitist)
            idx = np.arange(n)
            tau[idx, ants[i_best].astype(int)] += fits[i_best]
            tau[idx, self.best_mask_.astype(int)] += self.best_fit_
            # محدود کردن فرومون برای جلوگیری از همگرایی زودرس
            tau = np.clip(tau, self.tau_min, self.tau_max)

            self.history_.append(self.best_fit_)
            print(f"Iter {it + 1:2d}/{self.n_iter} | best fitness = {self.best_fit_:.4f}"
                  f" | features = {self.best_mask_.sum()}")
        return self


def main():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.25, stratify=data.target, random_state=SEED)

    # ACO فقط داده آموزش را می‌بیند
    aco = ACOFeatureSelector().fit(X_train, y_train)
    mask = aco.best_mask_

    print("\nویژگی‌های انتخاب‌شده:")
    for name in data.feature_names[mask]:
        print("  -", name)

    for title, m in [("All features", np.ones_like(mask)), ("ACO features", mask)]:
        model = make_model().fit(X_train[:, m], y_train)
        pred = model.predict(X_test[:, m])
        print(f"\n=== {title} ({m.sum()}) | test accuracy = {accuracy_score(y_test, pred):.4f}")
        print(classification_report(y_test, pred, target_names=data.target_names, digits=3))

    plt.plot(range(1, len(aco.history_) + 1), aco.history_, marker="o")
    plt.xlabel("Iteration")
    plt.ylabel("Best fitness")
    plt.title("ACO convergence")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("aco_convergence.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
