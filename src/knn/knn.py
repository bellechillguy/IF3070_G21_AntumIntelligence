import numpy as np
import pickle

class KNNClassifier:
    def __init__(self, k=5, metric="euclidean", p=2):
        self.k = k
        self.metric = metric
        self.p = p
        self.x_train = None
        self.y_train = None

    def fit(self, x_train, y_train):
        self.x_train = np.array(x_train)
        self.y_train = np.array(y_train)
        return self

    def _calculate_distances(self, x_test):
        if self.metric == "euclidean":
            return np.sqrt(np.sum((self.x_train-x_test)**2, axis=1))
        elif self.metric == "manhattan":
            return np.sum(np.abs(self.x_train-x_test), axis=1)
        elif self.metric == "minkowski":
            if not np.isfinite(self.p) or self.p < 1:
                raise ValueError("p untuk Minkowski harus berhingga dan minimal 1")
            selisih = np.abs(self.x_train.astype(float, copy=False) - x_test)
            return np.sum(selisih ** self.p, axis=1) ** (1 / self.p)
        else:
            raise ValueError("Metric harus 'euclidean', 'manhattan', atau 'minkowski'")

    def _nearest_index(self, x):
        sorted_index = np.argsort(self._calculate_distances(x))
        nearest_index = sorted_index[0:self.k]
        return nearest_index
    
    def predict(self, test_data):
        '''
        Memprediksi label setiap data uji melalui voting mayoritas dari k tetangga terdekat.
        Jika suara seri, label terkecil dipilih.
        '''
        test_data = np.array(test_data)
        result = []

        for data in test_data:
            neighbor = self._nearest_index(data)
            neighbor_label = self.y_train[neighbor]
            
            label = np.unique(neighbor_label)
            total = []
            for nilai in label:
                total.append(np.sum(neighbor_label == nilai))

            selected_label = label[np.argmax(total)]
            result.append(selected_label)
        
        return np.array(result)
        
    def predict_prob(self, test_data):
        '''
        Mengestimasi probabilitas label 1 untuk setiap data uji
        '''
        test_data = np.array(test_data)
        prob_result = []

        for data in test_data:
            neighbor = self._nearest_index(data)
            neighbor_label = self.y_train[neighbor]

            probability = np.sum(neighbor_label == 1)/len(neighbor_label)
            prob_result.append(probability)

        return np.array(prob_result)

