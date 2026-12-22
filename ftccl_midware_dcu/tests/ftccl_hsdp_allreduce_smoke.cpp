// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
#include <hip/hip_runtime.h>
#include <mpi.h>
#include <nccl.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define CUDACHECK(cmd) do { \
  hipError_t e = (cmd); \
  if (e != hipSuccess) { \
    fprintf(stderr, "rank %d HIP error %s:%d %s\n", gRank, __FILE__, __LINE__, hipGetErrorString(e)); \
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

static bool releaseBypassTrigger(const std::string& bypassDir, int rank) {
  const std::string trigger = bypassDir + "/trigger";
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    const std::string pending = trigger + ".pending";
    if (rename(pending.c_str(), trigger.c_str()) != 0) {
      fprintf(stderr, "rank 0 could not release bypass trigger: %s\n", strerror(errno));
      MPI_Abort(MPI_COMM_WORLD, 1);
      return false;
    }
    printf("HSDP_SMOKE_BYPASS_RELEASE generation=1\n");
    fflush(stdout);
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (!exists(trigger.c_str())) {
    if (std::chrono::steady_clock::now() >= deadline) {
      fprintf(stderr, "rank %d timed out waiting for bypass trigger\n", rank);
      MPI_Abort(MPI_COMM_WORLD, 1);
      return false;
    }
    usleep(10000);
  }
  return true;
}

static bool containsRank(const std::vector<int>& ranks, int rank) {
  return std::find(ranks.begin(), ranks.end(), rank) != ranks.end();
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

static void writeMarker(const std::string& path) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) {
    fprintf(stderr, "rank %d open %s failed: %s\n", gRank, path.c_str(), strerror(errno));
    exit(1);
  }
  fprintf(f, "%d\n", getpid());
  fclose(f);
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int mpiRank = -1;
  int mpiSize = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);

  if (argc < 4) {
    if (mpiRank == 0) fprintf(stderr, "usage: %s rank nranks count [events] [replica_size]\n", argv[0]);
    MPI_Finalize();
    return 1;
  }
  int rank = atoi(argv[1]);
  int nranks = atoi(argv[2]);
  int count = atoi(argv[3]);
  int events = argc > 4 ? atoi(argv[4]) : 1;
  int replicaSize = argc > 5 ? atoi(argv[5]) : 0;
  gRank = rank;
  if (rank != mpiRank || nranks != mpiSize) {
    fprintf(stderr, "rank mapping mismatch args=%d/%d mpi=%d/%d\n", rank, nranks, mpiRank, mpiSize);
    MPI_Finalize();
    return 1;
  }

  int devCount = 0;
  CUDACHECK(hipGetDeviceCount(&devCount));
  int localRank = rank;
  if (const char* envLocalRank = getenv("OMPI_COMM_WORLD_LOCAL_RANK")) {
    localRank = atoi(envLocalRank);
  }
  CUDACHECK(hipSetDevice(localRank % devCount));

  std::string bypassDir = getenv("FTCCL_BYPASS_DIR") ? getenv("FTCCL_BYPASS_DIR") : "/tmp/ftccl_hsdp_bypass";
  std::vector<int> configuredFailed = configuredFailedRanks(bypassDir, nranks);
  bool continuous = getenv("FTCCL_HSDP_CONTINUOUS_EVENTS") != nullptr;
  const char* middlewareBypassEnv = getenv("FTCCL_HSDP_SMOKE_MIDDLEWARE_BYPASS");
  const bool middlewareBypass = middlewareBypassEnv && strcmp(middlewareBypassEnv, "1") == 0;
  if (events < 1) events = 1;
  if (!continuous) events = 1;
  if (replicaSize <= 0) replicaSize = (int)configuredFailed.size();
  if (replicaSize <= 0) replicaSize = 2;

  hipStream_t stream;
  CUDACHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  float* dSend = nullptr;
  float* dRecv = nullptr;
  CUDACHECK(hipMalloc(&dSend, count * sizeof(float)));
  CUDACHECK(hipMalloc(&dRecv, count * sizeof(float)));

  std::vector<int> activeRanks(nranks);
  for (int r = 0; r < nranks; ++r) activeRanks[r] = r;
  ncclComm_t comm = nullptr;
  int current_index = -1;
  bool survivor = true;
  int survivorCount = nranks;

  auto rebuildComm = [&]() -> int {
    if (comm != nullptr) {
      if (comm != nullptr) ncclCommAbort(comm);
      comm = nullptr;
    }
    current_index = -1;
    for (size_t i = 0; i < activeRanks.size(); ++i) {
      if (activeRanks[i] == rank) current_index = (int)i;
    }
    survivor = current_index >= 0;
    survivorCount = (int)activeRanks.size();
    ncclUniqueId id;
    if (!activeRanks.empty() && rank == activeRanks[0]) NCCLCHECK(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, activeRanks.empty() ? 0 : activeRanks[0], MPI_COMM_WORLD);
    if (survivor) NCCLCHECK(ncclCommInitRank(&comm, survivorCount, id, current_index));
    return 0;
  };
  if (rebuildComm() != 0) return 1;

  bool inflight = getenv("FTCCL_HSDP_INFLIGHT_SMOKE") != nullptr;
  if (inflight) {
    std::vector<int> parentRanks(nranks);
    std::vector<int> survivorRanks;
    for (int r = 0; r < nranks; ++r) {
      parentRanks[r] = r;
      if (!containsRank(configuredFailed, r)) survivorRanks.push_back(r);
    }
    std::string trigger = bypassDir + "/trigger";
    NCCLCHECK(fcclRegisterReplicaAllReducePlanForRanks(
        1, nranks, parentRanks.data(), (int)survivorRanks.size(),
        survivorRanks.data(), trigger.c_str()));
  }

  for (int generation = 0; generation <= events; ++generation) {
    int iter = generation;
    if (survivor || middlewareBypass) {
      float input = rank + 1.0f + iter;
      CUDACHECK(hipMemcpy(dSend, &input, sizeof(float), hipMemcpyHostToDevice));
      CUDACHECK(hipMemset(dRecv, 0, count * sizeof(float)));
      if (inflight && iter == 0 && configuredFailed.size() && containsRank(configuredFailed, rank)) {
        hipDeviceProp_t properties;
        CUDACHECK(hipGetDeviceProperties(&properties, rank % devCount));
        delayKernel<<<1, 1, 0, stream>>>(
            (unsigned long long)properties.clockRate * 1000ULL * 5ULL);
        CUDACHECK(hipGetLastError());
      }
      NCCLCHECK(ncclGroupStart());
      NCCLCHECK(ncclAllReduce(dSend, dRecv, count, ncclFloat32, ncclSum, comm, stream));
      NCCLCHECK(ncclGroupEnd());
      if (inflight && iter == 0) {
        writeMarker(bypassDir + "/submitted." + std::to_string(rank));
      }
      CUDACHECK(hipStreamSynchronize(stream));
      if (survivor && !(inflight && iter == 0)) {
        float observed = 0.0f;
        CUDACHECK(hipMemcpy(&observed, dRecv, sizeof(float), hipMemcpyDeviceToHost));
        float expected = 0.0f;
        for (int r : activeRanks) expected += r + 1.0f + iter;
        if (observed != expected) {
          fprintf(stderr, "rank %d generation %d mismatch observed=%f expected=%f\n", rank, generation, observed, expected);
          return 2;
        }
        printf("HSDP_SMOKE_PASS rank=%d iter=%d generation=%d observed=%f survivor_count=%d\n",
               rank, iter, generation, observed, survivorCount);
        fflush(stdout);
      }
    }
    if (!continuous || generation == events) continue;
    std::string failedFile = bypassDir + "/failed_ranks." + std::to_string(generation + 1);
    std::vector<int> failedNow = parseRanks(readSmallFile(failedFile), nranks);
    if (failedNow.empty()) failedNow = configuredFailed;
    std::vector<int> nextActive;
    for (int r : activeRanks) {
      if (!containsRank(failedNow, r)) nextActive.push_back(r);
    }
    if (middlewareBypass) {
      if (!releaseBypassTrigger(bypassDir, rank)) return 1;
      activeRanks.swap(nextActive);
      survivor = containsRank(activeRanks, rank);
      survivorCount = (int)activeRanks.size();
      continue;
    }
    if (survivor && !containsRank(failedNow, rank)) {
      std::vector<int> localSurvivorRanks;
      for (size_t i = 0; i < activeRanks.size(); ++i) {
        if (!containsRank(failedNow, activeRanks[i])) localSurvivorRanks.push_back((int)i);
      }
      NCCLCHECK(ncclCommPrepareSurvivorTopo(comm, (int)localSurvivorRanks.size(), localSurvivorRanks.data()));
      NCCLCHECK(ncclCommActivateSurvivorTopo(comm, (int)localSurvivorRanks.size(), localSurvivorRanks.data()));
    }
    activeRanks.swap(nextActive);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rebuildComm() != 0) return 1;
    MPI_Barrier(MPI_COMM_WORLD);
  }

  if (middlewareBypass) MPI_Barrier(MPI_COMM_WORLD);
  hipFree(dSend);
  hipFree(dRecv);
  if (comm != nullptr) ncclCommAbort(comm);
  hipStreamDestroy(stream);
  MPI_Finalize();
  return 0;
}
