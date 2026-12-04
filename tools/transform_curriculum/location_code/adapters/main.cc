#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include "lib/openlocationcode.h"

namespace olc = openlocationcode;
int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        std::string op, a, b, c;
        std::getline(input, op, '\t');
        std::getline(input, a, '\t');
        if (op == "validity") {
            std::cout << olc::IsValid(a) << '\t' << olc::IsShort(a) << '\t' << olc::IsFull(a);
        } else if (op == "decode") {
            auto area = olc::Decode(a);
            std::cout << area.GetCodeLength() << '\t' << std::llround(area.GetLatitudeLo() * 25000000)
                      << '\t' << std::llround(area.GetLongitudeLo() * 8192000)
                      << '\t' << std::llround(area.GetLatitudeHi() * 25000000)
                      << '\t' << std::llround(area.GetLongitudeHi() * 8192000);
        } else {
            std::getline(input, b, '\t');
            std::getline(input, c, '\t');
            if (op == "encode") std::cout << olc::Encode({std::stod(a), std::stod(b)}, std::stoi(c));
            else if (op == "shorten") std::cout << olc::Shorten(a, {std::stod(b), std::stod(c)});
            else if (op == "recover") std::cout << olc::RecoverNearest(a, {std::stod(b), std::stod(c)});
            else throw std::invalid_argument("unknown operation");
        }
        std::cout << '\n';
    }
}
