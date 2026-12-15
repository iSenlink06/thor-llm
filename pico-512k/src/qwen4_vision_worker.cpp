#include "common/checkMacros.h"
#include "common/trtUtils.h"
#include "multimodal/common/imageUtils.h"
#include "multimodal/qwen3/qwen3vlViTRunner.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace trt_edgellm;

namespace {

bool read_exact(int fd, void* dst, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r == 0) {
            return false;
        } else {
            if (errno == EINTR) continue;
            return false;
        }
    }
    return true;
}

bool write_exact(int fd, void const* src, size_t n) {
    uint8_t const* p = static_cast<uint8_t const*>(src);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::write(fd, p + sent, n - sent);
        if (w > 0) {
            sent += static_cast<size_t>(w);
        } else if (w < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

class ExposedQwen3ViT : public rt::Qwen3VLViTRunner {
public:
    using rt::Qwen3VLViTRunner::Qwen3VLViTRunner;

    bool encodeImages(std::vector<rt::imageUtils::ImageData> images,
                      std::vector<rt::VisionSpan>& outSpans,
                      std::vector<uint16_t>& outEmbedsBf16,
                      int32_t& outHiddenSize,
                      cudaStream_t stream,
                      std::string& err) {
        try {
            rt::LLMGenerationRequest req;
            rt::LLMGenerationRequest::Request r;
            r.imageBuffers = std::move(images);
            req.requests.push_back(std::move(r));

            outSpans.clear();
            std::vector<int64_t> spansPerReq;
            imagePreprocess(req, outSpans, spansPerReq, stream, /*recordMetrics=*/false);
            if (!infer(stream)) {
                err = "Qwen3VLViTRunner::infer failed";
                return false;
            }

            rt::Tensor const& emb = getOutputEmbedding();
            auto const shape = emb.getShape();
            if (shape.getNumDims() != 2) {
                err = "unexpected output embedding rank";
                return false;
            }
            int64_t const totalToks = shape[0];
            int64_t const hid = shape[1];
            outHiddenSize = static_cast<int32_t>(hid);

            std::vector<__half> hostHalf(static_cast<size_t>(totalToks * hid));
            CUDA_CHECK(cudaMemcpyAsync(hostHalf.data(), emb.rawPointer(),
                                       hostHalf.size() * sizeof(__half),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            outEmbedsBf16.resize(hostHalf.size());
            for (size_t i = 0; i < hostHalf.size(); ++i) {
                __nv_bfloat16 bf = __float2bfloat16(__half2float(hostHalf[i]));
                uint16_t bits;
                std::memcpy(&bits, &bf, sizeof(bits));
                outEmbedsBf16[i] = bits;
            }
            return true;
        } catch (std::exception const& e) {
            err = e.what();
            return false;
        }
    }
};

void send_err(int fd, std::string const& msg) {
    int32_t st = -1;
    uint32_t elen = static_cast<uint32_t>(msg.size());
    write_exact(fd, &st, sizeof(st));
    write_exact(fd, &elen, sizeof(elen));
    if (elen > 0) write_exact(fd, msg.data(), elen);
}

} // namespace

int main(int argc, char** argv) {
    std::string visualDir;
    std::string ckptDir;
    std::string sockPath = "/tmp/qwen4-vision.sock";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--visual-dir" && i + 1 < argc) visualDir = argv[++i];
        else if (a == "--ckpt-dir" && i + 1 < argc) ckptDir = argv[++i];
        else if (a == "--sock" && i + 1 < argc) sockPath = argv[++i];
    }
    if (visualDir.empty()) {
        std::fprintf(stderr, "Usage: %s --visual-dir DIR [--ckpt-dir DIR] [--sock PATH]\n", argv[0]);
        return 1;
    }

    ::signal(SIGPIPE, SIG_IGN);
    loadEdgellmPluginLib();

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    auto runner = std::make_unique<ExposedQwen3ViT>(visualDir, 1, 1024, stream, ckptDir);
    runner->loadExternalWeights(visualDir, ckptDir, stream);
    runner->initialize(stream);
    int64_t const ctxMemBytes = runner->getRequiredContextMemorySize();
    rt::Tensor ctxMem({ctxMemBytes}, rt::DeviceType::kGPU, DataType::kINT8, "qwen4_vision_ctx");
    if (!runner->setContextMemory(ctxMem)) {
        std::fprintf(stderr, "[qwen4-vision] setContextMemory failed (bytes=%lld)\n", (long long)ctxMemBytes);
        return 1;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::fprintf(stderr, "[qwen4-vision] ready: visual=%s ctx_mem=%.2f MiB sock=%s\n",
                 visualDir.c_str(), ctxMemBytes / (1024.0 * 1024.0), sockPath.c_str());

    ::unlink(sockPath.c_str());
    int sfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) {
        std::perror("socket");
        return 1;
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sockPath.size() >= sizeof(addr.sun_path)) {
        std::fprintf(stderr, "sockPath too long\n");
        return 1;
    }
    std::strncpy(addr.sun_path, sockPath.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        return 1;
    }
    if (::listen(sfd, 32) != 0) {
        std::perror("listen");
        return 1;
    }

    while (true) {
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        uint32_t numImages = 0;
        if (!read_exact(cfd, &numImages, sizeof(numImages))) {
            ::close(cfd);
            continue;
        }
        if (numImages == 0) {
            int32_t ok = 0;
            write_exact(cfd, &ok, sizeof(ok));
            ::close(cfd);
            continue;
        }
        if (numImages > 64) {
            send_err(cfd, "too many images");
            ::close(cfd);
            continue;
        }

        std::vector<rt::imageUtils::ImageData> imgs;
        imgs.reserve(numImages);
        bool decOk = true;
        std::string errMsg;
        for (uint32_t i = 0; i < numImages; ++i) {
            uint32_t blen = 0;
            if (!read_exact(cfd, &blen, sizeof(blen)) || blen == 0 || blen > 64 * 1024 * 1024) {
                decOk = false;
                errMsg = "invalid image payload size";
                break;
            }
            std::vector<uint8_t> bytes(blen);
            if (!read_exact(cfd, bytes.data(), blen)) {
                decOk = false;
                errMsg = "truncated image payload";
                break;
            }
            try {
                auto im = rt::imageUtils::loadRgbImageFromEncodedBytes(bytes.data(), bytes.size());
                if (im.buffer == nullptr) {
                    decOk = false;
                    errMsg = "decoded image buffer is null";
                    break;
                }
                im.doResize = true;
                imgs.push_back(std::move(im));
            } catch (std::exception const& e) {
                decOk = false;
                errMsg = std::string("image decode failed: ") + e.what();
                break;
            }
        }
        if (!decOk) {
            send_err(cfd, errMsg);
            ::close(cfd);
            continue;
        }

        std::vector<rt::VisionSpan> spans;
        std::vector<uint16_t> embedsBf16;
        int32_t hiddenSize = 0;
        if (!runner->encodeImages(std::move(imgs), spans, embedsBf16, hiddenSize, stream, errMsg)) {
            send_err(cfd, errMsg);
            ::close(cfd);
            continue;
        }

        int32_t ok = 0;
        uint32_t nSpans = static_cast<uint32_t>(spans.size());
        uint32_t totalToks = hiddenSize > 0 ? static_cast<uint32_t>(embedsBf16.size() / static_cast<size_t>(hiddenSize)) : 0;
        uint32_t hidU = static_cast<uint32_t>(hiddenSize);
        write_exact(cfd, &ok, sizeof(ok));
        write_exact(cfd, &nSpans, sizeof(nSpans));
        for (auto const& s : spans) {
            int32_t g[4] = {
                static_cast<int32_t>(s.llm.llmGridT),
                static_cast<int32_t>(s.llm.llmGridH),
                static_cast<int32_t>(s.llm.llmGridW),
                static_cast<int32_t>(s.llm.numTokens)
            };
            write_exact(cfd, g, sizeof(g));
        }
        write_exact(cfd, &totalToks, sizeof(totalToks));
        write_exact(cfd, &hidU, sizeof(hidU));
        if (!embedsBf16.empty()) {
            write_exact(cfd, embedsBf16.data(), embedsBf16.size() * sizeof(uint16_t));
        }
        ::close(cfd);
    }
    ::close(sfd);
    ::unlink(sockPath.c_str());
    return 0;
}
