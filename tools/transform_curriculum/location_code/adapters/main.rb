require_relative 'lib/plus_codes/open_location_code'

STDIN.set_encoding('UTF-8')
olc = PlusCodes::OpenLocationCode.new
STDIN.each_line do |line|
  op, a, b, c = line.chomp.split("\t", -1)
  result = case op
           when 'encode' then olc.encode(Float(a), Float(b), Integer(c))
           when 'shorten' then olc.shorten(a, Float(b), Float(c))
           when 'recover' then olc.recover_nearest(a, Float(b), Float(c))
           when 'validity' then [olc.valid?(a), olc.short?(a), olc.full?(a)].map { |v| v ? 1 : 0 }.join("\t")
           when 'decode'
             area = olc.decode(a)
             [area.code_length, (area.south_latitude * 25000000).round, (area.west_longitude * 8192000).round,
              (area.north_latitude * 25000000).round, (area.east_longitude * 8192000).round].join("\t")
           else raise 'unknown operation'
           end
  puts result
end
