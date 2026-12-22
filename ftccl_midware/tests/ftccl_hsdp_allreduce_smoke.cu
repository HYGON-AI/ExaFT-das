// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vector>

#define CUDACHECK(cmd) do { \
  cudaError_t e = (cmd); \
  if (e != cudaSuccess) { \
    fprintf(stderr, "rank %d CUDA error %s:%d %s\n", gRank, __FILE__, __LINE__, cudaGetErrorString(e)); \
    return 1; \
  } \
} while (0)

#define NCCLCHECK(cmd) do { \
  ncclResult_t r = (cmd); \
  if (r != ncclSuccess) { \
    fprintf(stderr, "rank %d NCCL error %s:%d %s\n", gRank, __FILE__, __LINE__, ncclGetErrorString(r)); \
    return 1; \
  } \
} while (0)

static int gRank = -1;

__global__ static void delayKernel(unsigned long long cycles) {
  unsigned long long start = clock64();
  while (clock64() - start < cycles) {}
}

static bool exists(const char* path) {
  struct stat st;
  return stat(path, &st) == 0;
}

static bool containsRank(const std::vector<int>& ranks, int rank) {
  return std::find(ranks.begin(), ranks.end(), rank) != ranks.end();
}

static double nowSec() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int waitFile(const char* path, int timeoutSec) {
  double deadline = nowSec() + timeoutSec;
  while (nowSec() < deadline) {
    if (exists(path)) return 0;
    usleep(10000);
  }
  fprintf(stderr, "rank %d timeout waiting for %s\n", gRank, path);
  return 1;
}

static std::string readSmallFile(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return "";
  char buf[4096];
  size_t n = fread(buf, 1, sizeof(buf) - 1, f);
  fclose(f);
  buf[n] = 0;
  return std::string(buf);
}

static std::vector<int> parseRanks(const std::string& raw, int nranks) {
  std::vector<int> ranks;
  size_t start = 0;
  while (start < raw.size()) {
    size_t end = raw.find(',', start);
    std::string token = raw.substr(start, end == std::string::npos ? std::string::npos : end - start);
    token.erase(std::remove_if(token.begin(), token.end(), [](unsigned char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }), token.end());
    if (!token.empty()) {
      int rank = atoi(token.c_str());
      if (rank < 0 || rank >= nranks) {
        fprintf(stderr, "rank %d invalid failed rank %d for world size %d\n", gRank, rank, nranks);
        exit(1);
      }
      ranks.push_back(rank);
    }
    if (end == std::string::npos) break;
    start = end + 1;
  }
  std::sort(ranks.begin(), ranks.end());
  ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
  return ranks;
}

static std::vector<int> configuredFailedRanks(const std::string& bypassDir, int nranks) {
  const char* failedEnv = getenv("FTCCL_BYPASS_FAILED_RANKS");
  if (failedEnv && failedEnv[0]) return parseRanks(failedEnv, nranks);
  std::string fromFile = readSmallFile(bypassDir + "/failed_ranks");
  if (!fromFile.empty()) return parseRanks(fromFile, nranks);
  const char* deadEnv = getenv("FTCCL_BYPASS_DEAD_RANK");
  if (deadEnv && deadEnv[0]) return parseRanks(deadEnv, nranks);
  return {};
}

static void writeUniqueId(const char* path, const ncclUniqueId* id) {
  char tmp[4096];
  snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, getpid());
  FILE* f = fopen(tmp, "wb");
  if (!f) {
    fprintf(stderr, "rank %d open %s failed: %s\n", gRank, tmp, strerror(errno));
    exit(1);
  }
  fwrite(id, sizeof(*id), 1, f);
  fclose(f);
  rename(tmp, path);
}

static void writeMarker(const std::string& path) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) {
    fprintf(stderr, "rank %d open %s failed: %s\n", gRank, path.c_str(), strerror(errno));
    exit(1);
  }
  fprintf(f, "%d\n", getpid());
  fclose(f);
}

static void readUniqueId(const char* path, ncclUniqueId* id) {
  if (waitFile(path, 30) != 0) exit(1);
  FILE* f = fopen(path, "rb");
  if (!f || fread(id, sizeof(*id), 1, f) != 1) {
    fprintf(stderr, "rank %d read unique id failed\n", gRank);
    exit(1);
  }
  fclose(f);
}

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: %s rank nranks id_file count\n", argv[0]);
    return 1;
  }
  int rank = atoi(argv[1]);
  int nranks = atoi(argv[2]);
  const char* idFile = argv[3];
  int count = atoi(argv[4]);
  gRank = rank;

  int devCount = 0;
  CUDACHECK(cudaGetDeviceCount(&devCount));
  CUDACHECK(cudaSetDevice(rank % devCount));

  ncclUniqueId id;
  if (rank == 0) {
    NCCLCHECK(ncclGetUniqueId(&id));
    writeUniqueId(idFile, &id);
  } else {
    readUniqueId(idFile, &id);
  }

  ncclComm_t comm = nullptr;
  NCCLCHECK(ncclCommInitRank(&comm, nranks, id, rank));

  cudaStream_t stream;
  CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  float* dSend = nullptr;
  float* dRecv = nullptr;
  CUDACHECK(cudaMalloc(&dSend, count * sizeof(float)));
  CUDACHECK(cudaMalloc(&dRecv, count * sizeof(float)));

  std::string bypassDir = getenv("FTCCL_BYPASS_DIR") ? getenv("FTCCL_BYPASS_DIR") : "/tmp/ftccl_hsdp_bypass";
  std::vector<int> failedRanks = configuredFailedRanks(bypassDir, nranks);
  int survivorCount = nranks - (int)failedRanks.size();
  bool survivor = !containsRank(failedRanks, rank);
  bool inflight = getenv("FTCCL_HSDP_INFLIGHT_SMOKE") != nullptr;
  if (inflight) {
    std::vector<int> parentRanks(nranks);
    std::vector<int> survivorRanks;
    for (int r = 0; r < nranks; ++r) {
      parentRanks[r] = r;
      if (!containsRank(failedRanks, r)) survivorRanks.push_back(r);
    }
    std::string trigger = bypassDir + "/trigger";
    NCCLCHECK(fcclRegisterReplicaAllReducePlanForRanks(
        1, nranks, parentRanks.data(), (int)survivorRanks.size(),
        survivorRanks.data(), trigger.c_str()));
  }

  for (int iter = 0; iter < 3; ++iter) {
    float input = rank + 1.0f + iter;
    CUDACHECK(cudaMemcpy(dSend, &input, sizeof(float), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemset(dRecv, 0, count * sizeof(float)));
    if (inflight && iter == 0 && !survivor) {
      cudaDeviceProp properties;
      CUDACHECK(cudaGetDeviceProperties(&properties, rank % devCount));
      delayKernel<<<1, 1, 0, stream>>>(
          (unsigned long long)properties.clockRate * 1000ULL * 5ULL);
      CUDACHECK(cudaGetLastError());
    }
    NCCLCHECK(ncclGroupStart());
    NCCLCHECK(ncclAllReduce(dSend, dRecv, count, ncclFloat32, ncclSum, comm, stream));
    NCCLCHECK(ncclGroupEnd());
    if (inflight && iter == 0) {
      writeMarker(bypassDir + "/submitted." + std::to_string(rank));
    }
    CUDACHECK(cudaStreamSynchronize(stream));
    if (survivor) {
      if (inflight && iter == 0) continue;
      float observed = 0.0f;
      CUDACHECK(cudaMemcpy(&observed, dRecv, sizeof(float), cudaMemcpyDeviceToHost));
      float expected = 0.0f;
      bool bypassActive = exists((bypassDir + "/activate." + std::to_string(rank)).c_str());
      for (int r = 0; r < nranks; ++r) {
        if (!bypassActive || !containsRank(failedRanks, r)) expected += r + 1.0f + iter;
      }
      if (observed != expected) {
        fprintf(stderr, "rank %d iter %d mismatch observed=%f expected=%f\n", rank, iter, observed, expected);
        return 2;
      }
      printf("HSDP_SMOKE_PASS rank=%d iter=%d observed=%f survivor_count=%d\n",
             rank, iter, observed, bypassActive ? survivorCount : nranks);
      fflush(stdout);
    }
  }

  cudaFree(dSend);
  cudaFree(dRecv);
  ncclCommAbort(comm);
  cudaStreamDestroy(stream);
  return 0;
}
