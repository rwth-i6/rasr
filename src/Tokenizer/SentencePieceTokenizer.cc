/** Copyright 2026 RWTH Aachen University. All rights reserved.
 *
 *  Licensed under the RWTH ASR License (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.hltpr.rwth-aachen.de/rwth-asr/rwth-asr-license.html
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

#include "SentencePieceTokenizer.hh"

#include <Core/Protobuf.hh>
#include <Core/StringUtilities.hh>

#include "Text.hh"

namespace {

// SentencePiece represents blanks by this character
std::string const whitespace = "\u2581";

bool endsWith(std::string const& text, std::string const& suffix) {
    return text.size() >= suffix.size() and text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Field numbers and piece types of sentencepiece_model.proto
u32 const modelPiecesField               = 1u;
u32 const modelTrainerSpecField          = 2u;
u32 const pieceTypeField                 = 3u;
u32 const trainerWhitespaceAsSuffixField = 24u;
u64 const normalPieceType                = 1u;
u64 const unknownPieceType               = 2u;
u64 const controlPieceType               = 3u;
u64 const userDefinedPieceType           = 4u;

// The status codes of SentencePiece are the same as those of RASR
Core::Status convertStatus(sentencepiece::util::Status const& status) {
    if (status.ok()) {
        return {};
    }
    return Core::Status(static_cast<Core::StatusCode>(status.code()), "SentencePiece error: " + status.ToString());
}

}  // namespace

namespace Tokenizer {

const Core::ParameterString SentencePieceTokenizer::paramModelFile(
        "model-file",
        "SentencePiece model file",
        "");

Core::Expected<TokenizerRef> SentencePieceTokenizer::create(Core::Configuration const& config) {
    std::shared_ptr<SentencePieceTokenizer> sentencePiece(new SentencePieceTokenizer(config));
    TRY(sentencePiece->load());
    return sentencePiece;
}

Core::Expected<std::vector<AbstractTokenizer::TokenId>> SentencePieceTokenizer::encode(std::string const& text) const {
    std::vector<int> pieceIds;
    TRY(convertStatus(processor_.Encode(text, &pieceIds)));
    return std::vector<TokenId>(pieceIds.begin(), pieceIds.end());
}

Core::Expected<std::string> SentencePieceTokenizer::decode(std::vector<TokenId> const& ids) const {
    for (auto id : ids) {
        TRY(checkTokenId(id));
    }
    std::string text;
    TRY(convertStatus(processor_.Decode(std::vector<int>(ids.begin(), ids.end()), &text)));
    return text;
}

Core::Expected<u32> SentencePieceTokenizer::vocabularySize() const {
    return processor_.GetPieceSize();
}

Core::Expected<AbstractTokenizer::TokenId> SentencePieceTokenizer::tokenStrToId(std::string const& token) const {
    // `PieceToId` returns the unknown id for unknown pieces
    int pieceId = processor_.PieceToId(token);
    if (processor_.IsUnknown(pieceId) and processor_.IdToPiece(pieceId) != token) {
        return std::unexpected(Core::Status(Core::StatusCode::NotFound, "Token '" + token + "' is not part of the vocabulary"));
    }
    return pieceId;
}

Core::Expected<std::string> SentencePieceTokenizer::tokenIdToStr(TokenId id) const {
    // `IdToPiece` does not check the range
    TRY(checkTokenId(id));
    return processor_.IdToPiece(id);
}

Core::Expected<AbstractTokenizer::WordBoundaryMarks> SentencePieceTokenizer::wordBoundaryMarks(TokenId id) const {
    TRY(checkTokenId(id));
    std::string const& piece = processor_.IdToPiece(id);
    if (standalonePieces_[id]) {
        return WordBoundaryMarks{true, true};
    }
    if (whitespaceAsSuffix_) {
        return WordBoundaryMarks{false, endsWith(piece, whitespace), whitespacePieces_[id]};
    }
    return WordBoundaryMarks{Core::startsWith(piece, whitespace), false, whitespacePieces_[id]};
}

Core::Expected<std::vector<std::string>> SentencePieceTokenizer::tokenize(std::string const& text) const {
    std::vector<std::string> tokens;
    TRY(convertStatus(processor_.Encode(text, &tokens)));
    return tokens;
}

Core::Expected<std::string> SentencePieceTokenizer::detokenize(std::vector<std::string> const& tokens) const {
    std::string text;
    TRY(convertStatus(processor_.Decode(tokens, &text)));
    return text;
}

SentencePieceTokenizer::SentencePieceTokenizer(Core::Configuration const& config)
        : Core::Component(config),
          Precursor(config),
          whitespaceAsSuffix_(false) {}

Core::Status SentencePieceTokenizer::load() {
    std::string modelFile = paramModelFile(config);
    auto        status    = processor_.Load(modelFile);
    if (not status.ok()) {
        // SentencePiece reports malformed models as internal errors
        auto code = status.code() == sentencepiece::util::StatusCode::kNotFound ? Core::StatusCode::NotFound : Core::StatusCode::InvalidFileFormat;
        return Core::Status(code, "Failed to load SentencePiece model '" + modelFile + "': " + status.ToString());
    }

    // The piece types and the option `treat_whitespace_as_suffix` are read from the model, see sentencepiece_model.proto
    std::string  model       = processor_.serialized_model_proto();
    Core::Status parseStatus = Core::forEachProtobufField(model, [&](Core::ProtobufField const& field) -> Core::Status {
        if (field.number == modelPiecesField and field.wireType == 2u) {
            u64 type = normalPieceType;
            TRY(Core::forEachProtobufField(field.bytes, [&](Core::ProtobufField const& pieceField) {
                if (pieceField.number == pieceTypeField and pieceField.wireType == 0u) {
                    type = pieceField.varint;
                }
                return Core::Status();
            }));
            standalonePieces_.push_back(type == unknownPieceType or type == controlPieceType or type == userDefinedPieceType);
        }
        else if (field.number == modelTrainerSpecField and field.wireType == 2u) {
            TRY(Core::forEachProtobufField(field.bytes, [&](Core::ProtobufField const& trainerField) {
                if (trainerField.number == trainerWhitespaceAsSuffixField and trainerField.wireType == 0u) {
                    whitespaceAsSuffix_ = trainerField.varint != 0u;
                }
                return Core::Status();
            }));
        }
        return {};
    });
    if (not parseStatus.ok() or standalonePieces_.size() != static_cast<size_t>(processor_.GetPieceSize())) {
        return Core::Status(Core::StatusCode::InvalidFileFormat, "Failed to read the pieces of SentencePiece model '" + modelFile + "'");
    }

    whitespacePieces_.assign(standalonePieces_.size(), false);
    for (size_t id = 0ul; id < standalonePieces_.size(); ++id) {
        std::string text;
        if (not standalonePieces_[id]) {
            TRY(convertStatus(processor_.Decode(std::vector<int>{static_cast<int>(id)}, &text)));
            whitespacePieces_[id] = isWhitespace(text);
        }
    }

    log("Loaded SentencePiece model with vocabulary size %d from '%s'", processor_.GetPieceSize(), modelFile.c_str());
    return {};
}

}  // namespace Tokenizer
