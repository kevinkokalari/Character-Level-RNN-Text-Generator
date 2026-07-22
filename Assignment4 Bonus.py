import numpy as np
from torch_gradient_computations_column_wise import *
import copy, pickle, time
import matplotlib.pyplot as plt


def plotSmoothLoss(smooth_loss, filename="smooth_loss.png"):
    plt.figure(figsize=(10, 5))
    plt.plot(smooth_loss)
    plt.xlabel("Update step")
    plt.ylabel("Smooth loss")
    plt.title("Smooth loss during training")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def plotBatchSmoothLoss(smooth_loss_b1, smooth_loss_b10, filename="smooth_loss_batch_comparison.png"):
    plt.figure(figsize=(10, 5))
    plt.plot(smooth_loss_b1, label="B = 1")
    plt.plot(smooth_loss_b10, label="B = 10")
    plt.xlabel("Update step")
    plt.ylabel("Smooth loss")
    plt.title("Smooth loss during training: batch size comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def readDataFile(book_dir:str="./", file_name:str = "goblet_book.txt"):
    book_path = book_dir + 'goblet_book.txt'
    fid = open(book_path, "r")
    book_data = fid.read()
    fid.close()
    return book_data


def getData():
    file_content = readDataFile()

    unique_chars = list(set(file_content))

    K = len(unique_chars) # input/output dim

    char_to_ind = {}
    ind_to_char = {}

    for i in range(K):
        char_to_ind[unique_chars[i]] = i
        ind_to_char[i] = unique_chars[i]

    return file_content, unique_chars, K, char_to_ind, ind_to_char


def getBatch(data, char_to_ind, K, n, B, starts):

    X = np.zeros(shape=(K, n, B))
    Y = np.zeros(shape=(K, n, B))
    
    for j in range(B):
        start_ind = starts[j]
        X_chars = data[start_ind:start_ind+n]
        Y_chars = data[start_ind+1:start_ind+n+1]

        for i in range(n):
            X[char_to_ind[X_chars[i]], i, j] = 1
            Y[char_to_ind[Y_chars[i]], i, j] = 1

        
    return X, Y

def softmax(score: np.array, T=1.0) -> np.array:
    return np.exp(score / T) /  np.sum(np.exp(score / T), axis=0) #!!!: 1.transpose * exp(score) = sum(exp(score))


def crossEntropyLoss(P, Y):
    return -np.log(np.dot(Y, P))


def relativeError(a, b):
    return np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b)))


def initParams(rng, K, m=100, eta=0.001, seq_length=25):

    RNN = {}
    RNN['m'] = m # hidden state dim
    RNN['eta'] = eta
    RNN['seq_length'] = seq_length # n

    RNN['b'] = np.zeros(shape=(m, 1))
    RNN['c'] = np.zeros(shape=(K, 1))

    RNN['U'] = (1/np.sqrt(2*K))*rng.standard_normal(size = (m, K))
    RNN['W'] = (1/np.sqrt(2*m))*rng.standard_normal(size = (m, m))
    RNN['V'] = (1/np.sqrt(m))*rng.standard_normal(size = (K, m))
    return RNN

def synthesize(RNN, h0, x0, n, rng, temperature=1.0, nucleus=None):
    Y = np.zeros(shape=(x0.shape[0], n))
    ht = h0
    xt = x0
    for i in range(n):
        at = RNN["W"] @ ht + RNN["U"] @ xt + RNN['b']
        ht = np.tanh(at)
        ot = RNN["V"] @ ht + RNN['c']

        pt = softmax(ot, temperature)

        if nucleus is not None:
            K = pt.shape[0]
            pt_copy = pt.flatten()
            order = np.argsort(pt_copy, axis=0)[::-1] # Sorts to ascending and then reverses it
            sorted_probs = pt_copy[order]
            p_prime = 0
            sum_p = np.cumsum(sorted_probs) # Aggregate sum in a descending order.
            k_t = np.searchsorted(sum_p, nucleus) + 1 # without +1, then we wouldnt pass the b nucleus boundary in the inequslity

            pt = np.zeros(shape=(K,1))
            pt[order[:k_t], 0] = pt_copy[order[:k_t]] / sum_p[k_t - 1]


        assert abs(np.sum(pt) - 1.0) < 1e-9, np.sum(pt)
        cp = np.cumsum(pt, axis=0)
        a = rng.uniform(size=1)
        ii = np.argmax(cp - a > 0)
        Y[ii, i] = 1
        xt = np.zeros(shape=(x0.shape[0], 1))
        xt[ii,0] = 1

    
    return Y

def initAdam(RNN):
    adamState = {
        "t": 0,
        "m": {"V": None, "W": None, "U": None, "b": None, "c": None}, 
        "v": {"V": None, "W": None, "U": None, "b": None, "c": None}
    }

    for k in ["V", "W", "U", "b", "c"]:
        adamState["m"][k] = np.zeros_like(RNN[k]) 
        adamState["v"][k] = np.zeros_like(RNN[k]) 

    return adamState



def forwardPass(RNN, X, Y, h_prev):
    K = X.shape[0]  
    n = X.shape[1]
    B = X.shape[2]
    m = RNN["m"]
    

    cache = {}
    loss = 0

    A = np.zeros(shape=(m, n, B))
    H = np.zeros(shape=(m, n+1, B))
    #O = np.zeros(shape=(K, n, B))
    #P = np.zeros(shape=(K, n, B))

    H[:, 0, :] = h_prev#.flatten()


    x_indices = np.argmax(X, axis=0)
    b = RNN['b']#.flatten()

    for i in range(0, n):

        A[:, i, :] = RNN["W"] @ H[:, i, :] + RNN["U"][:, x_indices[i]] + b
        H[:, i+1, :] = np.tanh(A[:, i, :])


    H_reshape = H[:, 1:, :].reshape((m, n*B))

    O_flat = RNN["V"] @ H_reshape + RNN['c']
    O = O_flat.reshape((K, n, B))
    P = softmax(O)


    loss = -np.sum(np.log(np.sum(Y * P, axis=0))) / (n * B)
    
    cache["A"] = A
    cache["H"] = H
    cache["O"] = O
    cache["P"] = P
    cache["X"] = X

    h_last = H[:, n, :]

    return loss, cache, h_last

def backwardPass(RNN, X, Y, cache):
    K = X.shape[0]
    n = X.shape[1]
    B = X.shape[2]
    m = RNN["m"]
    grads = {}

    #A = cache["A"]
    H = cache["H"] 
    P = cache["P"]
    
    dL_dO = -(Y - P) / ( n * B)
    dL_dO_flat = dL_dO.reshape((K, n*B))
    H_flat = H[:, 1:, :].reshape(m, n*B)
    dL_dV = dL_dO_flat @ H_flat.T 

    dL_dh = np.zeros(shape=(RNN["m"], n, B))
    dL_da = np.zeros(shape=(RNN["m"], n+1, B))

    #dL_dh[:, n-1, :] = RNN["V"].T @ dL_dO[:, n-1]
    

    for t in range(n-1, -1, -1):

        dL_dh[:, t, :] = RNN["V"].T @ dL_dO[:, t, :] + RNN["W"].T @ dL_da[:, t+1, :]

        dL_da[:, t, :] = dL_dh[:, t, :] * (1 - H[:, t+1, :]**2) # Bcs: tanh(A[:,t]) = H[:, t+1] from forward pass 


    dL_da = dL_da[:, :n, :]
    dL_db = dL_da.sum(axis=(1,2),  keepdims=True).reshape((m,1))
    dL_dc = dL_dO.sum(axis=(1,2),  keepdims=True).reshape((K,1))

    dL_da_flat = dL_da.reshape((m, n*B))
    H_prev_flat = H[:, :-1, :].reshape((m, n*B))

    dL_dW = np.dot(dL_da_flat, H_prev_flat.T)
    dL_dU = np.zeros_like(RNN["U"])
    X_flat = X.reshape((K, n*B))
  
    x_indices = np.argmax(X, axis=0).reshape(n*B)
    np.add.at(dL_dU, (slice(None), x_indices), dL_da_flat)
    #for i in range(n): 
    #    dL_dU[:, x_indices[i]] += dL_da[:, i]
  


    grads["V"] = dL_dV
    grads["W"] = dL_dW
    grads["U"] = dL_dU
    #grads["O"] = dL_dO
    grads["b"] = dL_db
    grads["c"] = dL_dc

    return grads


def adam(RNN, grads, adamState, eta, eps=1e-8, beta1=0.9, beta2=0.999):
    
    adamState["t"] += 1

    for k in ["V", "W", "U", "b", "c"]:
        adamState["m"][k] = beta1 * adamState["m"][k] + (1 - beta1) * grads[k]
        m_hat = adamState["m"][k] / (1 - beta1 ** adamState["t"])
 
        adamState["v"][k] = beta2 * adamState["v"][k] + (1 - beta2) * grads[k]**2
        v_hat = adamState["v"][k] / (1 - beta2 ** adamState["t"])

        RNN[k] = RNN[k] - (eta / (np.sqrt( v_hat ) + eps)) * m_hat
    
    return RNN, adamState

    



def debugSynth():
    n = 25
    m = 100
    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X_chars = data[0:n]
    Y_chars = data[1:n+1]

    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    h0 = np.zeros(shape=(m, 1))

    for i in range(n):
        X[char_to_ind[X_chars[i]], i] = 1
        Y[char_to_ind[Y_chars[i]], i] = 1

    RNN = initParams(rng=rng, K=K)
    x0 = X[:, 0:1] #Numpy slicing issue fix
    print("Shape x0:", x0.shape)
    print("Shape h0:", h0.shape)
    print("---------------")
    Y_onehot = synthesize(RNN, h0,x0,n,rng)
    indices = np.argmax(Y_onehot, axis=0)   # shape (n,) — one index per column
    text = ''.join(ind_to_char[i] for i in indices)
    print(text)
    print(Y)


def debugForwardPass():
    n = 25
    m = 100
    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X_chars = data[0:n]
    Y_chars = data[1:n+1]

    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    h0 = np.zeros(shape=(m, 1))

    for i in range(n):
        X[char_to_ind[X_chars[i]], i] = 1
        Y[char_to_ind[Y_chars[i]], i] = 1

    RNN = initParams(rng=rng, K=K)
    loss, cache, h_last = forwardPass(RNN, X, Y, h0.flatten())
    print("loss:", loss)
    print("expected (log K):", np.log(K))


def debugGrads():
    n = 25
    m = 10

    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X_chars = data[0:n]
    Y_chars = data[1:n+1]

    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    h0 = np.zeros(shape=(m, 1))

    for i in range(n):
        X[char_to_ind[X_chars[i]], i] = 1
        Y[char_to_ind[Y_chars[i]], i] = 1

    RNN = initParams(rng=rng, K=K, m=m, seq_length=n)
    loss, cache, h_last = forwardPass(RNN, X, Y, h0.flatten())
    
    grads = backwardPass(RNN, X, Y, cache)
    torch_grads = ComputeGradsWithTorch(X, np.argmax(Y, axis=0), h0, RNN)

    for k in ["V", "W", "U", "b", "c"]:
        print(k, relativeError(grads[k], torch_grads[k]))


def debugAdam():

    n = 25
    m = 10
   

    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X_chars = data[0:n]
    Y_chars = data[1:n+1]

    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    h0 = np.zeros(shape=(m, 1))

    for i in range(n):
        X[char_to_ind[X_chars[i]], i] = 1
        Y[char_to_ind[Y_chars[i]], i] = 1

    

    RNN = initParams(rng=rng, K=K, m=m, seq_length=n)
    adamState = initAdam(RNN)   
    loss, cache, h_last = forwardPass(RNN, X, Y, h0.flatten())
    
    grads = backwardPass(RNN, X, Y, cache)
    loss1, cache, _ = forwardPass(RNN, X, Y, h0.flatten())

    RNN, adamState = adam(RNN, grads, adamState, eta=0.001)
    loss2, _, _ = forwardPass(RNN, X, Y, h0.flatten())
    print("Is:", loss1, ">", loss2, "?")
    print(loss1 > loss2)


def debugBatchForwardPass():
    n = 25
    m = 100
    B = 3
    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X, Y = getBatch(data,char_to_ind,K,n, B, [0, 1000, 2000])
    h0 = np.zeros((m, 3))

    RNN = initParams(rng=rng, K=K)
    loss, cache, h_last = forwardPass(RNN, X, Y, h0)
    print("loss:", loss)
    print("expected (log K):", np.log(K))


def debugBatchGrads():
    n = 25
    m = 10
    B = 3
    starts=[0, 1000, 2000]


    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()

    X, Y = getBatch(data,char_to_ind,K,n, B, starts)
    h0 = np.zeros((m, B))
    h0_single = np.zeros((m, 1))

    RNN = initParams(rng=rng, K=K, m=m, seq_length=n)
    loss, cache, h_last = forwardPass(RNN, X, Y, h0)
    
    grads = backwardPass(RNN, X, Y, cache)

    torch_grads_arr = []
    for j in range(B):
        torch_grads_arr.append(ComputeGradsWithTorch(X[:, :, j], np.argmax(Y[:, :, j], axis=0), h0_single, RNN))

    mean_torch = {}
    for k in ["V", "W", "U", "b", "c"]:
        mean_torch[k] = sum(tg[k] for tg in torch_grads_arr) / B

    for k in ["V", "W", "U", "b", "c"]:
        print(k, relativeError(grads[k], mean_torch[k]))




def saveModel(smooth_loss, samples, best_RNN, best_loss, char_to_ind, ind_to_char, filename="training_log.pkl"):
    with open(filename, "wb") as f:
        pickle.dump({
            "smooth_loss": smooth_loss,
            "samples": samples,
            "best_RNN": best_RNN,
            "best_loss": best_loss,
            "char_to_ind": char_to_ind,
            "ind_to_char": ind_to_char,
        }, f)
    return

def testSampling():
    rng = np.random.default_rng()

    with open("training_log.pkl", "rb") as f:
        log = pickle.load(f)
    best_RNN = log["best_RNN"]
    char_to_ind = log["char_to_ind"]
    ind_to_char = log["ind_to_char"]
    K = len(char_to_ind)
    m = best_RNN["m"]

    print("best_RNN keys:", best_RNN.keys())
    print("V shape:", best_RNN["V"].shape)
    print("W shape:", best_RNN["W"].shape)

    h0 = np.zeros((m, 1))
    x0 = np.zeros((K, 1))
    x0[char_to_ind['.'], 0] = 1

    n = 200


    with open("samplesTempNucleus.txt", "w") as f:
        f.write("=== TEMPERATURE ===\n")
        for T in [0.5, 1.0, 1.5]:
            Y = synthesize(best_RNN, h0, x0, n, rng, temperature=T, nucleus=None)
            txt = ''.join(ind_to_char[i] for i in np.argmax(Y, axis=0))
            f.write(f"\n--- T = {T} ---\n{txt}\n")
            print(f"T={T}:\n{txt}\n")

        f.write("\n=== NUCLEUS ===\n")
        for theta in [0.3, 0.7, 0.9]:
            Y = synthesize(best_RNN, h0, x0, n, rng, temperature=1.0, nucleus=theta)
            txt = ''.join(ind_to_char[i] for i in np.argmax(Y, axis=0))
            f.write(f"\n--- theta = {theta} ---\n{txt}\n")
            print(f"theta={theta}:\n{txt}\n")

    return


def timeGradientCalcs():

    itter = 1000

    n = 25
    m = 100
   

    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()
    X_chars = data[0:n]
    Y_chars = data[1:n+1]

    X = np.zeros(shape=(K, n))
    Y = np.zeros(shape=(K, n))
    h0 = np.zeros(shape=(m, 1))

    for i in range(n):
        X[char_to_ind[X_chars[i]], i] = 1
        Y[char_to_ind[Y_chars[i]], i] = 1

    

    RNN = initParams(rng=rng, K=K, m=m, seq_length=n)

    start = time.perf_counter()
    for i in range(itter):
        loss, cache, h_last = forwardPass(RNN, X, Y, h0.flatten())
        grads = backwardPass(RNN, X, Y, cache)

    end = time.perf_counter()
    elapsed = end - start
    print(f"took {elapsed:.4f} seconds total")
    print(f"took {(elapsed/itter)*1000:.4f} ms per itteration")

    print("--------------------------------------")
    print("----------------TORCH-----------------")

    start = time.perf_counter()
    for i in range(itter):
        ComputeGradsWithTorch(X, np.argmax(Y, axis=0), h0, RNN)

    end = time.perf_counter()
    elapsed = end - start
    print(f"took {elapsed:.4f} seconds total")
    print(f"took {(elapsed/itter)*1000:.4f} ms per itteration")
    return



def generateBestPassage(best_RNN, m, K, rng, ind_to_char, char_to_ind, length=1000, seed_char='.'):
    h0 = np.zeros((m, 1))
    x0 = np.zeros((K, 1))
    x0[char_to_ind[seed_char], 0] = 1
    Y_synth = synthesize(best_RNN, h0, x0, length, rng)
    text = ''.join(ind_to_char[i] for i in np.argmax(Y_synth, axis=0))
    with open("best_passage.txt", "w") as f:
        f.write(text)
    return text


def train(rng, data, char_to_ind, ind_to_char, K, RNN, adamState, n, m, eta, B):
    e = [j * (len(data) // B) for j in range(B)]
    epoch = 0
    step = 0

    best_RNN = RNN
    best_loss = float("inf")

    hprev = np.zeros((m, B))
    smooth_loss = []
    samples = {}

    while step <= 100_000:
        X, Y = getBatch(data, char_to_ind, K, n, B, e)

        loss, cache, hprev = forwardPass(RNN, X, Y, hprev)

        if np.isnan(loss) or np.isinf(loss):
             break


        if len(smooth_loss) == 0:
            smooth_loss.append(loss)
        else:
            smooth_loss.append(smooth_loss[-1] * 0.999 + 0.001 * loss)

        if smooth_loss[-1] < best_loss:
            best_loss = smooth_loss[-1]
            best_RNN = copy.deepcopy(RNN)

        if step % 100 == 0:
            print(f"step {step}, smooth_loss {smooth_loss[-1]:.4f}")


        if step % 10_000 == 0 and B==1:
            Y_synth = synthesize(RNN, hprev.reshape(m, 1), X[:, 0:1, 0], 200, rng)
            text = ''.join(ind_to_char[i] for i in np.argmax(Y_synth, axis=0))
            samples[step] = text
            print(f"--- sample at step {step} ---\n{text}\n")
    
        grads = backwardPass(RNN, X, Y, cache)

        RNN, adamState = adam(RNN, grads, adamState, eta)

        step += 1
        e = [s + n for s in e]
        if max(e) > (len(data) - n - 1):
            e = [j * (len(data) // B) for j in range(B)]  
            epoch +=1
            hprev = np.zeros((m, B))

    return best_RNN, smooth_loss, samples, best_loss
        


def main():
    n = 25
    m = 100
    eta = 0.001
    T = 1.0
    B1 = 1
    B10 = 10
    nucleus = None

    rng = np.random.default_rng()
    data, unique_chars, K, char_to_ind, ind_to_char = getData()


    RNN1 = initParams(rng=rng, K=K)
    adamState1 = initAdam(RNN1)

    _, loss_b1, _, _ = train(rng, data, char_to_ind, ind_to_char, K, RNN1, adamState1, n, m, eta, B1)
    #saveModel(smooth_loss, samples, best_RNN, best_loss, char_to_ind, ind_to_char)

    RNN10 = initParams(rng=rng, K=K)
    adamState10 = initAdam(RNN10)

    _, loss_b10, _, _ = train(rng, data, char_to_ind, ind_to_char, K, RNN10, adamState10, n, m, eta, B10)


    plotBatchSmoothLoss(loss_b1, loss_b10)
    #passage = generateBestPassage(best_RNN, m, K, rng, ind_to_char, char_to_ind)
    #print("--- 1000-char passage from best model ---")
    #print(passage)


if __name__ == "__main__":
    main()



    